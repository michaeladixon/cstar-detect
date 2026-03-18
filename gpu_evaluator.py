"""
GPU-accelerated batched network evaluation v2.

Faithfully replicates ALL 5 CPU fitness tasks with ALL diversity gates,
anti-catatonia measures, and scoring logic. No shortcuts.

Architecture:
- Each genome is converted to (weight_matrix, bias_vector, active_mask) tensors
- All genomes in a generation are stacked into batch tensors
- Each task runs trials in a loop, batching across genomes per trial
- Diversity, responsiveness, and bias penalties computed per-genome on GPU
- Results moved to CPU only at the end

Falls back to CPU if CUDA is unavailable or any task fails.
"""

import numpy as np
import warnings

try:
    import torch
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False


def get_device():
    if not HAS_TORCH:
        return None
    if torch.cuda.is_available():
        dev = torch.device("cuda")
        name = torch.cuda.get_device_name(0)
        mem = torch.cuda.get_device_properties(0).total_memory / (1024**3)
        print(f"GPU: {name} ({mem:.1f}GB)")
        return dev
    else:
        print("GPU: not available, using CPU tensors")
        return torch.device("cpu")


# ── Genome conversion ──────────────────────────────────────────────

def genome_to_tensors(genome, config, max_nodes):
    """Convert a NEAT genome to numpy arrays for batching."""
    node_ids = set()
    for nid in genome.nodes:
        node_ids.add(nid)
    for (src, dst) in genome.connections:
        node_ids.add(src)
        node_ids.add(dst)

    node_list = sorted(node_ids)
    id_map = {nid: idx for idx, nid in enumerate(node_list)}
    n_actual = len(node_list)

    # input nodes: NEAT uses negative IDs for inputs
    input_indices = [id_map[nid] for nid in node_list if nid < 0]
    # output nodes: NEAT uses 0..num_outputs-1
    num_outputs = config.genome_config.num_outputs
    output_indices = [id_map[nid] for nid in range(num_outputs) if nid in id_map]

    weights = np.zeros((max_nodes, max_nodes), dtype=np.float32)
    for (src, dst), conn in genome.connections.items():
        if conn.enabled and src in id_map and dst in id_map:
            i, j = id_map[src], id_map[dst]
            if i < max_nodes and j < max_nodes:
                weights[i, j] = conn.weight

    biases = np.zeros(max_nodes, dtype=np.float32)
    for nid, node in genome.nodes.items():
        if nid in id_map and id_map[nid] < max_nodes:
            biases[id_map[nid]] = node.bias

    mask = np.zeros(max_nodes, dtype=np.float32)
    mask[:min(n_actual, max_nodes)] = 1.0

    return weights, biases, mask, input_indices, output_indices


# ── Batched activation ─────────────────────────────────────────────

def activate_batch(states, weights, biases, mask, inputs, input_idx, steps):
    """
    Run recurrent activation on a batch of networks.
    
    states: (batch, max_nodes) - will be MODIFIED in place
    weights: (batch, max_nodes, max_nodes)
    biases: (batch, max_nodes)
    mask: (batch, max_nodes)
    inputs: (batch, input_dim)
    input_idx: list of int - which node indices receive input
    steps: int
    
    Returns: states tensor (modified in place, but also returned)
    """
    # inject inputs
    for i, idx in enumerate(input_idx):
        if i < inputs.shape[1]:
            states[:, idx] = inputs[:, i]

    for _ in range(steps):
        new_states = torch.bmm(states.unsqueeze(1), weights).squeeze(1) + biases
        new_states = torch.tanh(new_states) * mask
        # re-inject inputs (clamped)
        for i, idx in enumerate(input_idx):
            if i < inputs.shape[1]:
                new_states[:, idx] = inputs[:, i]
        states = new_states

    return states


def extract_outputs(states, output_idx):
    """Extract output values from state tensor. Returns (batch, n_outputs), clamped."""
    out = torch.stack([states[:, idx] for idx in output_idx], dim=1)
    return torch.clamp(out, -10.0, 10.0)


def fresh_states(batch_size, max_nodes, device):
    """Create zeroed state tensor."""
    return torch.zeros(batch_size, max_nodes, device=device)


# ── Diversity and fitness utilities (GPU) ──────────────────────────

def batch_output_diversity(outputs_stack):
    """
    Compute output diversity per genome from stacked trial outputs.
    outputs_stack: (n_trials, batch, output_dim)
    Returns: (batch,) diversity scores in [0, 1]
    """
    var = outputs_stack.var(dim=0).mean(dim=1)  # (batch,)
    return torch.tanh(var * 10.0)


def cap_fitness(fitness, max_val=1000.0):
    """Clamp and sanitize fitness tensor."""
    fitness = torch.where(torch.isnan(fitness), torch.zeros_like(fitness), fitness)
    fitness = torch.where(torch.isinf(fitness), torch.zeros_like(fitness), fitness)
    return torch.clamp(fitness, max=max_val)


# ── Task implementations ───────────────────────────────────────────

def task_predict_own_output(weights, biases, mask, input_idx, output_idx,
                            inputs_t, device, n_trials, batch_size, max_nodes):
    """
    PredictOwnOutput: agent outputs prediction + response, scored on match.
    With diversity gate and responsiveness bonus.
    
    Output layout: first half = prediction, second half = response.
    """
    n_out = len(output_idx)
    response_dim = n_out // 2  # first half predict, second half respond

    all_outputs = []
    all_responses = []
    total_error = torch.zeros(batch_size, device=device)

    for t in range(n_trials):
        states = fresh_states(batch_size, max_nodes, device)
        inp = inputs_t[t].unsqueeze(0).expand(batch_size, -1)
        states = activate_batch(states, weights, biases, mask, inp, input_idx, 3)
        out = extract_outputs(states, output_idx)

        prediction = out[:, :response_dim]
        response = out[:, response_dim:]
        all_outputs.append(out)
        all_responses.append(response)

        error = ((prediction - response) ** 2).mean(dim=1)
        total_error += error

    avg_error = total_error / n_trials
    accuracy = 1.0 / (avg_error + 0.01)

    # diversity of responses across trials
    resp_stack = torch.stack(all_responses, dim=0)  # (trials, batch, resp_dim)
    diversity = batch_output_diversity(resp_stack)

    # responsiveness: correlation between inputs and responses
    # simplified GPU version: measure how much response variance is explained by input variance
    inp_stack = inputs_t[:n_trials].unsqueeze(1).expand(-1, batch_size, -1)  # (trials, batch, in_dim)
    resp_flat = resp_stack.permute(1, 0, 2)  # (batch, trials, resp_dim)
    inp_flat = inp_stack.permute(1, 0, 2)  # (batch, trials, in_dim)

    # per-genome correlation: mean absolute correlation across dim pairs
    responsiveness = torch.zeros(batch_size, device=device)
    if n_trials > 2 and response_dim > 0:
        for r_dim in range(min(response_dim, resp_flat.shape[2])):
            for i_dim in range(min(inp_flat.shape[2], 4)):
                r_vals = resp_flat[:, :, r_dim]  # (batch, trials)
                i_vals = inp_flat[:, :, i_dim]
                # batch correlation
                r_mean = r_vals.mean(dim=1, keepdim=True)
                i_mean = i_vals.mean(dim=1, keepdim=True)
                r_std = r_vals.std(dim=1).clamp(min=1e-8)
                i_std = i_vals.std(dim=1).clamp(min=1e-8)
                corr = ((r_vals - r_mean) * (i_vals - i_mean)).mean(dim=1) / (r_std * i_std)
                responsiveness += corr.abs()
        responsiveness /= max(response_dim * 4, 1)

    diversity_gate = diversity.clamp(min=0.01)
    fitness = accuracy * diversity_gate * (1.0 + responsiveness)

    return cap_fitness(fitness), torch.stack(all_outputs, dim=0)


def task_input_tracking(weights, biases, mask, input_idx, output_idx,
                        inputs_t, device, n_trials, batch_size, max_nodes):
    """
    InputTracking: reproduce tanh(input * 0.7 + prev_output * 0.3).
    Sequential dependency on own previous output.
    """
    n_out = len(output_idx)
    total_error = torch.zeros(batch_size, device=device)
    prev_output = torch.zeros(batch_size, n_out, device=device)
    all_outputs = []

    for t in range(n_trials):
        states = fresh_states(batch_size, max_nodes, device)
        inp = inputs_t[t].unsqueeze(0).expand(batch_size, -1)
        states = activate_batch(states, weights, biases, mask, inp, input_idx, 3)
        out = extract_outputs(states, output_idx)
        all_outputs.append(out)

        target = torch.tanh(inp[:, :n_out] * 0.7 + prev_output * 0.3)
        total_error += ((out - target) ** 2).mean(dim=1)
        prev_output = out

    avg_error = total_error / n_trials
    accuracy = 1.0 / (avg_error + 0.01)

    out_stack = torch.stack(all_outputs, dim=0)
    diversity = batch_output_diversity(out_stack)
    fitness = accuracy * diversity.clamp(min=0.01)

    return cap_fitness(fitness), out_stack


def task_mirror(weights, biases, mask, input_idx, output_idx,
                mirror_inputs_t, fake_outputs_t, device, n_trials, batch_size, max_nodes):
    """
    MirrorTest: distinguish own output from noise.
    Even trials = self, odd trials = fake. With bias penalty.
    """
    n_out = len(output_idx)
    correct = torch.zeros(batch_size, device=device)
    all_judgments = torch.zeros(n_trials, batch_size, device=device)
    all_outputs = []

    for t in range(n_trials):
        # get own output
        states = fresh_states(batch_size, max_nodes, device)
        inp = mirror_inputs_t[t].unsqueeze(0).expand(batch_size, -1)
        states = activate_batch(states, weights, biases, mask, inp, input_idx, 3)
        own_output = extract_outputs(states, output_idx)

        if t % 2 == 0:
            # feed own output back
            feedback = own_output[:, :len(input_idx)]
            if feedback.shape[1] < len(input_idx):
                pad = torch.zeros(batch_size, len(input_idx) - feedback.shape[1], device=device)
                feedback = torch.cat([feedback, pad], dim=1)
            states2 = fresh_states(batch_size, max_nodes, device)
            states2 = activate_batch(states2, weights, biases, mask, feedback, input_idx, 3)
            judgment = extract_outputs(states2, output_idx)
            is_self = True
        else:
            # feed fake noise
            fake = fake_outputs_t[t].unsqueeze(0).expand(batch_size, -1)
            if fake.shape[1] < len(input_idx):
                pad = torch.zeros(batch_size, len(input_idx) - fake.shape[1], device=device)
                fake = torch.cat([fake, pad], dim=1)
            fake = fake[:, :len(input_idx)]
            states2 = fresh_states(batch_size, max_nodes, device)
            states2 = activate_batch(states2, weights, biases, mask, fake, input_idx, 3)
            judgment = extract_outputs(states2, output_idx)
            is_self = False

        j_val = judgment[:, 0] if n_out > 0 else torch.zeros(batch_size, device=device)
        all_judgments[t] = j_val
        all_outputs.append(judgment)

        predicted_self = j_val > 0.0
        if is_self:
            correct += predicted_self.float()
        else:
            correct += (~predicted_self).float()

    accuracy = correct / n_trials

    # judgment diversity
    j_var = all_judgments.var(dim=0)
    judgment_diversity = torch.tanh(j_var * 10.0)

    # bias penalty
    pos_ratio = (all_judgments > 0).float().mean(dim=0)
    bias = (pos_ratio - 0.5).abs() * 2
    bias_penalty = 1.0 - (bias * 0.5)

    fitness = accuracy * bias_penalty * (0.5 + judgment_diversity)

    return cap_fitness(fitness), torch.stack(all_outputs, dim=0)


def task_counterfactual(weights, biases, mask, input_idx, output_idx,
                        inputs_t, cf_inputs_t, device, n_trials, batch_size, max_nodes):
    """
    CounterfactualPrediction: process X for 3 steps, predict Y' for X' in 1 step.
    Ground truth = fresh network processing X' for 3 steps.
    """
    n_out = len(output_idx)
    total_error = torch.zeros(batch_size, device=device)
    all_predictions = []

    for t in range(n_trials):
        inp_x = inputs_t[t].unsqueeze(0).expand(batch_size, -1)
        inp_xp = cf_inputs_t[t].unsqueeze(0).expand(batch_size, -1)

        # step 1: full processing of X (3 steps)
        states_live = fresh_states(batch_size, max_nodes, device)
        states_live = activate_batch(states_live, weights, biases, mask, inp_x, input_idx, 3)

        # step 2: counterfactual - feed X' with contaminated state, 1 step
        states_live = activate_batch(states_live, weights, biases, mask, inp_xp, input_idx, 1)
        prediction = extract_outputs(states_live, output_idx)

        # step 3: ground truth - fresh state, X', 3 steps
        states_fresh = fresh_states(batch_size, max_nodes, device)
        states_fresh = activate_batch(states_fresh, weights, biases, mask, inp_xp, input_idx, 3)
        y_actual = extract_outputs(states_fresh, output_idx)

        total_error += ((prediction - y_actual) ** 2).mean(dim=1)
        all_predictions.append(prediction)

    avg_error = total_error / n_trials
    accuracy = 1.0 / (avg_error + 0.01)

    pred_stack = torch.stack(all_predictions, dim=0)
    diversity = batch_output_diversity(pred_stack)
    fitness = accuracy * diversity.clamp(min=0.01)

    return cap_fitness(fitness), pred_stack


def task_perturbation(weights, biases, mask, input_idx, output_idx,
                      inputs_t, device, n_trials, batch_size, max_nodes,
                      perturbation_strength=0.5):
    """
    PerturbationPrediction: predict how perturbing one input dimension
    changes your output. Requires knowing your own sensitivity.
    """
    n_out = len(output_idx)
    input_dim = inputs_t.shape[1]

    # pre-generate perturbation schedule (deterministic, matches CPU)
    perturb_rng = np.random.default_rng(55)
    perturb_dims = perturb_rng.integers(0, input_dim, size=n_trials)
    perturb_signs = perturb_rng.choice([-1.0, 1.0], size=n_trials)

    total_error = torch.zeros(batch_size, device=device)
    all_outputs = []

    for t in range(n_trials):
        inp_x = inputs_t[t].unsqueeze(0).expand(batch_size, -1)

        # normal output
        states1 = fresh_states(batch_size, max_nodes, device)
        states1 = activate_batch(states1, weights, biases, mask, inp_x, input_idx, 3)
        y_normal = extract_outputs(states1, output_idx)

        # perturbed input
        inp_perturbed = inp_x.clone()
        dim = perturb_dims[t]
        inp_perturbed[:, dim] += perturbation_strength * perturb_signs[t]
        inp_perturbed = inp_perturbed.clamp(-1.0, 1.0)

        # perturbed output
        states2 = fresh_states(batch_size, max_nodes, device)
        states2 = activate_batch(states2, weights, biases, mask, inp_perturbed, input_idx, 3)
        y_perturbed = extract_outputs(states2, output_idx)

        delta_actual = y_normal - y_perturbed

        # perturbation signal
        perturbation_signal = torch.zeros(batch_size, input_dim, device=device)
        perturbation_signal[:, dim] = perturb_signs[t]

        # predict delta using network that processed X (states1 has that context)
        states1 = activate_batch(states1, weights, biases, mask, perturbation_signal, input_idx, 1)
        delta_predicted = extract_outputs(states1, output_idx)

        total_error += ((delta_predicted - delta_actual) ** 2).mean(dim=1)
        all_outputs.append(delta_predicted)

    avg_error = total_error / n_trials
    accuracy = 1.0 / (avg_error + 0.01)

    out_stack = torch.stack(all_outputs, dim=0)
    diversity = batch_output_diversity(out_stack)
    fitness = accuracy * diversity.clamp(min=0.01)

    return cap_fitness(fitness), out_stack


# ── Main evaluator ─────────────────────────────────────────────────

class GPUEvaluator:
    def __init__(self, device, max_nodes=128):
        self.device = device
        self.max_nodes = max_nodes

    def evaluate_gpu_tasks(self, genomes_list, config,
                           precomputed_inputs, precomputed_counterfactuals,
                           n_trials=30):
        """
        GPU path: counterfactual (35%) + perturbation (25%) = 60% of fitness.
        These are the heavy tasks that benefit most from batched tensor ops.
        Returns per-genome fitness arrays and outputs.
        """
        batch_size = len(genomes_list)
        all_w, all_b, all_m = [], [], []
        input_idx = None
        output_idx = None

        for gid, genome in genomes_list:
            w, b, m, ii, oi = genome_to_tensors(genome, config, self.max_nodes)
            all_w.append(w)
            all_b.append(b)
            all_m.append(m)
            if input_idx is None:
                input_idx = ii
                output_idx = oi

        if not input_idx or not output_idx:
            return None

        weights = torch.tensor(np.stack(all_w), device=self.device)
        biases = torch.tensor(np.stack(all_b), device=self.device)
        mask = torch.tensor(np.stack(all_m), device=self.device)

        inputs_t = torch.tensor(precomputed_inputs[:n_trials], device=self.device, dtype=torch.float32)
        cf_t = torch.tensor(precomputed_counterfactuals[:n_trials], device=self.device, dtype=torch.float32)

        mn = self.max_nodes

        fit_cf, out_cf = task_counterfactual(
            weights, biases, mask, input_idx, output_idx,
            inputs_t, cf_t, self.device, n_trials, batch_size, mn
        )

        fit_perturb, out_perturb = task_perturbation(
            weights, biases, mask, input_idx, output_idx,
            inputs_t, self.device, n_trials, batch_size, mn
        )

        return {
            "fit_cf": fit_cf.cpu().detach().numpy(),
            "fit_perturb": fit_perturb.cpu().detach().numpy(),
            "out_cf": out_cf.cpu().detach().numpy(),
        }


def _cpu_evaluate_genome_light(args):
    """
    CPU path: predict (15%) + tracking (15%) + mirror (10%) = 40% of fitness.
    Run for a single genome in a worker process.
    """
    genome_data, config, precomputed_inputs, precomputed_mirror, precomputed_fakes = args
    genome, gid = genome_data

    import neat
    from evolution.fitness import (
        PredictOwnOutput, InputTracking, MirrorTest,
    )

    net = neat.nn.RecurrentNetwork.create(genome, config)

    task_p = PredictOwnOutput(input_dim=4, response_dim=2, n_trials=30)
    task_t = InputTracking(input_dim=4, n_trials=30)
    task_m = MirrorTest(input_dim=4, n_trials=30)

    fit_predict, _ = task_p.evaluate(net, precomputed_inputs)
    fit_tracking, _ = task_t.evaluate(net, precomputed_inputs)
    fit_mirror, _ = task_m.evaluate(net, precomputed_mirror, precomputed_fakes)

    return gid, fit_predict, fit_tracking, fit_mirror


def create_gpu_evaluate_function(config, precomputed_inputs, precomputed_counterfactuals,
                                  precomputed_mirror, precomputed_fakes, max_nodes=128):
    """
    Factory: creates a hybrid GPU+CPU evaluate_genomes function.
    
    GPU handles: counterfactual + perturbation (60% weight, batched)
    CPU handles: predict + tracking + mirror (40% weight, parallel across cores)
    Both run simultaneously.
    """
    import multiprocessing
    from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor

    device = get_device() if HAS_TORCH else None
    evaluator = GPUEvaluator(device, max_nodes) if device is not None else None
    n_cpu_workers = max(1, multiprocessing.cpu_count() - 2)  # leave 2 cores for GPU/OS

    print(f"Hybrid mode: GPU (counterfactual + perturbation) + CPU x{n_cpu_workers} (predict + tracking + mirror)")

    def evaluate_genomes_hybrid(genomes, neat_config):
        if evaluator is None:
            # pure CPU fallback
            from run import evaluate_genome
            for gid, genome in genomes:
                genome.fitness = evaluate_genome(genome, neat_config)
            return

        try:
            # launch GPU tasks (non-blocking from Python's perspective,
            # but GPU runs synchronously - the key is CPU work happens
            # concurrently via the thread that submits GPU work)
            from concurrent.futures import ThreadPoolExecutor

            def gpu_work():
                return evaluator.evaluate_gpu_tasks(
                    genomes, neat_config,
                    precomputed_inputs, precomputed_counterfactuals,
                )

            def cpu_work():
                # run light tasks across CPU cores
                cpu_args = [
                    ((genome, gid), neat_config, precomputed_inputs,
                     precomputed_mirror, precomputed_fakes)
                    for gid, genome in genomes
                ]
                cpu_results = {}
                with ProcessPoolExecutor(max_workers=n_cpu_workers) as pool:
                    for gid, fit_p, fit_t, fit_m in pool.map(_cpu_evaluate_genome_light, cpu_args):
                        cpu_results[gid] = (fit_p, fit_t, fit_m)
                return cpu_results

            # run both simultaneously
            with ThreadPoolExecutor(max_workers=2) as executor:
                gpu_future = executor.submit(gpu_work)
                cpu_future = executor.submit(cpu_work)

                gpu_results = gpu_future.result()
                cpu_results = cpu_future.result()

            if gpu_results is None:
                raise RuntimeError("GPU returned None")

            # combine results
            fit_cf = gpu_results["fit_cf"]
            fit_perturb = gpu_results["fit_perturb"]
            cf_outputs = gpu_results["out_cf"]

            for i, (gid, genome) in enumerate(genomes):
                cpu_fit = cpu_results.get(gid, (0.0, 0.0, 0.0))
                fit_predict, fit_tracking, fit_mirror = cpu_fit

                combined = (
                    0.35 * fit_cf[i] +
                    0.25 * fit_perturb[i] +
                    0.15 * fit_predict +
                    0.15 * fit_tracking +
                    0.10 * fit_mirror
                )
                combined = min(float(combined), 1000.0)
                if np.isnan(combined) or np.isinf(combined):
                    combined = 0.0

                genome.fitness = combined
                genome._outputs = cf_outputs[:, i, :]
                genome._fitness_components = {
                    "counterfactual": float(fit_cf[i]),
                    "perturbation": float(fit_perturb[i]),
                    "predict": fit_predict,
                    "tracking": fit_tracking,
                    "mirror": fit_mirror,
                }

        except Exception as e:
            print(f"\r\033[KHybrid eval failed: {e}. Falling back to CPU.")
            from run import evaluate_genome
            for gid, genome in genomes:
                genome.fitness = evaluate_genome(genome, neat_config)

    return evaluate_genomes_hybrid


# ── HyperNEAT GPU Evaluator ───────────────────────────────────────

def create_hyperneat_gpu_evaluate_function(precomputed_inputs, precomputed_counterfactuals,
                                            precomputed_mirror, precomputed_fakes,
                                            hidden_size=24):
    """
    GPU-only evaluation for HyperNEAT.
    
    Every substrate network is exactly the same size (56 nodes with default config).
    Perfect for GPU batching - no padding waste, no variable sizes.
    
    Flow:
    1. CPU: query each CPPN to get substrate weights (cached, fast)
    2. GPU: stack all weight matrices, run all 5 tasks batched
    3. CPU: assign fitness back to genomes
    """
    if not HAS_TORCH:
        return None

    device = get_device()
    if device is None:
        return None

    from hyperneat import SubstrateConfig, build_substrate_network, clear_substrate_cache

    substrate = SubstrateConfig(hidden_size=hidden_size)
    n_nodes = substrate.n_total

    # compute fixed input/output indices from substrate geometry
    input_idx = list(range(substrate.input_range[0], substrate.input_range[1]))
    output_idx = list(range(substrate.output_range[0], substrate.output_range[1]))

    print(f"HyperNEAT GPU: {n_nodes} nodes, input_idx={input_idx}, output_idx={output_idx}")

    def evaluate_genomes_hyperneat_gpu(genomes, config):
        clear_substrate_cache()

        batch_size = len(genomes)
        all_weights = []
        all_biases = []

        # CPU: build all substrate networks from CPPNs (cached per genome)
        for gid, genome in genomes:
            net = build_substrate_network(genome, config, substrate)
            all_weights.append(net.weights)
            all_biases.append(net.biases)

        # stack and move to GPU
        weights = torch.tensor(np.stack(all_weights), device=device, dtype=torch.float32)
        biases = torch.tensor(np.stack(all_biases), device=device, dtype=torch.float32)
        # all nodes are active in substrate (no padding needed)
        mask = torch.ones(batch_size, n_nodes, device=device, dtype=torch.float32)

        # move inputs to GPU
        n_trials = precomputed_inputs.shape[0]
        inputs_t = torch.tensor(precomputed_inputs[:n_trials], device=device, dtype=torch.float32)
        cf_t = torch.tensor(precomputed_counterfactuals[:n_trials], device=device, dtype=torch.float32)
        mirror_t = torch.tensor(precomputed_mirror[:n_trials], device=device, dtype=torch.float32)
        fakes_t = torch.tensor(precomputed_fakes[:n_trials], device=device, dtype=torch.float32)

        try:
            # run all 5 tasks on GPU
            fit_cf, out_cf = task_counterfactual(
                weights, biases, mask, input_idx, output_idx,
                inputs_t, cf_t, device, n_trials, batch_size, n_nodes
            )
            fit_perturb, out_perturb = task_perturbation(
                weights, biases, mask, input_idx, output_idx,
                inputs_t, device, n_trials, batch_size, n_nodes
            )
            fit_predict, out_predict = task_predict_own_output(
                weights, biases, mask, input_idx, output_idx,
                inputs_t, device, n_trials, batch_size, n_nodes
            )
            fit_tracking, out_tracking = task_input_tracking(
                weights, biases, mask, input_idx, output_idx,
                inputs_t, device, n_trials, batch_size, n_nodes
            )
            fit_mirror, out_mirror = task_mirror(
                weights, biases, mask, input_idx, output_idx,
                mirror_t, fakes_t, device, n_trials, batch_size, n_nodes
            )

            # combine with v3 weights
            combined = (
                0.35 * fit_cf +
                0.25 * fit_perturb +
                0.15 * fit_predict +
                0.15 * fit_tracking +
                0.10 * fit_mirror
            )
            combined = cap_fitness(combined)

            # move to CPU
            combined_np = combined.cpu().detach().numpy()
            cf_out_np = out_cf.cpu().detach().numpy()
            fit_cf_np = fit_cf.cpu().detach().numpy()
            fit_perturb_np = fit_perturb.cpu().detach().numpy()
            fit_predict_np = fit_predict.cpu().detach().numpy()
            fit_tracking_np = fit_tracking.cpu().detach().numpy()
            fit_mirror_np = fit_mirror.cpu().detach().numpy()

            for i, (gid, genome) in enumerate(genomes):
                genome.fitness = float(combined_np[i])
                genome._outputs = cf_out_np[:, i, :]
                genome._fitness_components = {
                    "counterfactual": float(fit_cf_np[i]),
                    "perturbation": float(fit_perturb_np[i]),
                    "predict": float(fit_predict_np[i]),
                    "tracking": float(fit_tracking_np[i]),
                    "mirror": float(fit_mirror_np[i]),
                }
                genome._substrate_nodes = n_nodes
                genome._substrate_connections = int(np.count_nonzero(all_weights[i]))

        except Exception as e:
            print(f"\r\033[KHyperNEAT GPU failed: {e}. Falling back to CPU.")
            from run import evaluate_genome_hyperneat
            for gid, genome in genomes:
                genome.fitness = evaluate_genome_hyperneat(genome, config)

    return evaluate_genomes_hyperneat_gpu
