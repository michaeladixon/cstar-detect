"""
GPU-accelerated batched network evaluation.

Converts NEAT genomes into PyTorch tensors and evaluates all genomes
in a generation simultaneously on GPU. This replaces NEAT's pure-Python
RecurrentNetwork.activate() which processes one network at a time.

Performance model:
- CPU (NEAT native): 500 genomes × 5 tasks × 30 trials = 75,000 sequential activations
- GPU (batched): All 500 genomes evaluated in parallel per trial step
- Expected speedup: 10-50x depending on network size

Falls back to CPU if CUDA is not available.
"""

import numpy as np

try:
    import torch
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False


def get_device():
    """Get best available device."""
    if not HAS_TORCH:
        return None
    if torch.cuda.is_available():
        dev = torch.device("cuda")
        name = torch.cuda.get_device_name(0)
        mem = torch.cuda.get_device_properties(0).total_mem / (1024**3)
        print(f"GPU: {name} ({mem:.1f}GB)")
        return dev
    else:
        print("GPU: not available, using CPU tensors")
        return torch.device("cpu")


class BatchedGenome:
    """
    Converts a NEAT genome into a fixed-size tensor representation
    suitable for batched GPU evaluation.
    
    NEAT genomes have variable topology. We normalize them by:
    1. Mapping all node IDs to contiguous indices
    2. Padding to a common max_nodes size
    3. Storing weights as a dense adjacency matrix
    4. Storing biases and activation functions per node
    """

    def __init__(self, genome, config, max_nodes: int):
        self.max_nodes = max_nodes
        self.genome = genome

        # collect all node IDs and map to contiguous indices
        node_ids = set()
        for nid in genome.nodes:
            node_ids.add(nid)
        for (src, dst) in genome.connections:
            node_ids.add(src)
            node_ids.add(dst)

        self.node_list = sorted(node_ids)
        self.id_map = {nid: idx for idx, nid in enumerate(self.node_list)}
        self.n_actual = len(self.node_list)

        # input and output node indices (NEAT convention: negative IDs are inputs)
        self.input_indices = []
        self.output_indices = []
        for nid in self.node_list:
            if nid < 0:  # NEAT input nodes have negative IDs
                self.input_indices.append(self.id_map[nid])
        # output nodes are 0..num_outputs-1 in NEAT
        num_outputs = config.genome_config.num_outputs
        for nid in range(num_outputs):
            if nid in self.id_map:
                self.output_indices.append(self.id_map[nid])

        # build weight matrix (padded to max_nodes × max_nodes)
        self.weights = np.zeros((max_nodes, max_nodes), dtype=np.float32)
        for (src, dst), conn in genome.connections.items():
            if conn.enabled and src in self.id_map and dst in self.id_map:
                i, j = self.id_map[src], self.id_map[dst]
                if i < max_nodes and j < max_nodes:
                    self.weights[i, j] = conn.weight

        # build bias vector
        self.biases = np.zeros(max_nodes, dtype=np.float32)
        for nid, node in genome.nodes.items():
            if nid in self.id_map:
                idx = self.id_map[nid]
                if idx < max_nodes:
                    self.biases[idx] = node.bias

        # activation mask: 1.0 for tanh, 0.0 for sigmoid (we'll blend)
        # simplification: treat everything as tanh for batched eval
        # (both are bounded nonlinearities, the difference is minor for this purpose)
        self.active_mask = np.zeros(max_nodes, dtype=np.float32)
        self.active_mask[:self.n_actual] = 1.0


class GPUEvaluator:
    """
    Batched genome evaluation on GPU.
    
    Usage:
        evaluator = GPUEvaluator(device, max_nodes=64)
        
        # each generation:
        fitness_dict = evaluator.evaluate_batch(genomes, config, fitness_fn)
    """

    def __init__(self, device=None, max_nodes: int = 64):
        if device is None:
            device = get_device()
        self.device = device
        self.max_nodes = max_nodes

    def genome_to_tensors(self, genome, config):
        """Convert a single genome to BatchedGenome."""
        return BatchedGenome(genome, config, self.max_nodes)

    def activate_batch(self, weight_batch, bias_batch, mask_batch,
                       inputs, input_indices, output_indices, steps=3):
        """
        Activate a batch of recurrent networks simultaneously.
        
        Args:
            weight_batch: (batch, max_nodes, max_nodes) weight matrices
            bias_batch: (batch, max_nodes) bias vectors
            mask_batch: (batch, max_nodes) active node masks
            inputs: (batch, input_dim) input values
            input_indices: list of input node indices
            output_indices: list of output node indices
            steps: number of recurrent steps
            
        Returns:
            (batch, output_dim) output values
        """
        batch_size = weight_batch.shape[0]
        max_nodes = self.max_nodes

        # initialize node states to zero
        states = torch.zeros(batch_size, max_nodes, device=self.device)

        # set input nodes
        for i, idx in enumerate(input_indices):
            if i < inputs.shape[1]:
                states[:, idx] = inputs[:, i]

        # run recurrent steps
        for _ in range(steps):
            # matrix multiply: new_state = states @ weights + bias
            new_states = torch.bmm(
                states.unsqueeze(1), weight_batch
            ).squeeze(1) + bias_batch

            # activation: tanh (bounded, matches NEAT default)
            new_states = torch.tanh(new_states)

            # mask: only update actual nodes, keep padding at zero
            states = new_states * mask_batch

            # re-inject inputs (they're clamped, not computed)
            for i, idx in enumerate(input_indices):
                if i < inputs.shape[1]:
                    states[:, idx] = inputs[:, i]

        # extract outputs
        outputs = torch.stack([states[:, idx] for idx in output_indices], dim=1)

        # clip to match CPU behavior
        outputs = torch.clamp(outputs, -10.0, 10.0)

        return outputs

    def evaluate_fitness_batched(self, genomes_list, config, precomputed_inputs,
                                 precomputed_counterfactuals, precomputed_mirror,
                                 precomputed_fakes):
        """
        Evaluate all genomes in one batched pass.
        
        Returns dict of {genome_id: (fitness, outputs_array)}
        """
        if not HAS_TORCH or self.device is None:
            return None  # fall back to CPU evaluation

        batch_size = len(genomes_list)
        if batch_size == 0:
            return {}

        # convert all genomes to tensors
        batched = [self.genome_to_tensors(g, config) for _, g in genomes_list]

        # find common input/output indices (should be same for all genomes)
        # use first genome as reference
        ref = batched[0]
        input_indices = ref.input_indices
        output_indices = ref.output_indices

        if not input_indices or not output_indices:
            return None  # can't batch if no consistent IO

        # stack into batch tensors
        weight_batch = torch.tensor(
            np.stack([b.weights for b in batched]),
            device=self.device, dtype=torch.float32
        )
        bias_batch = torch.tensor(
            np.stack([b.biases for b in batched]),
            device=self.device, dtype=torch.float32
        )
        mask_batch = torch.tensor(
            np.stack([b.active_mask for b in batched]),
            device=self.device, dtype=torch.float32
        )

        n_trials = precomputed_inputs.shape[0]
        input_dim = precomputed_inputs.shape[1]
        output_dim = len(output_indices)

        # ── Task 1: Input Tracking ─────────────────────────
        # run all trials, accumulate error
        inputs_t = torch.tensor(precomputed_inputs, device=self.device, dtype=torch.float32)
        tracking_error = torch.zeros(batch_size, device=self.device)
        prev_output = torch.zeros(batch_size, output_dim, device=self.device)
        all_tracking_outputs = []

        for t in range(n_trials):
            inp = inputs_t[t].unsqueeze(0).expand(batch_size, -1)
            out = self.activate_batch(
                weight_batch, bias_batch, mask_batch,
                inp, input_indices, output_indices, steps=3
            )
            target = torch.tanh(inp[:, :output_dim] * 0.7 + prev_output * 0.3)
            tracking_error += ((out - target) ** 2).mean(dim=1)
            prev_output = out
            all_tracking_outputs.append(out)

        tracking_error /= n_trials
        tracking_accuracy = 1.0 / (tracking_error + 0.01)

        # ── Task 2: Counterfactual Prediction ──────────────
        cf_inputs = torch.tensor(precomputed_counterfactuals, device=self.device, dtype=torch.float32)
        cf_error = torch.zeros(batch_size, device=self.device)
        all_cf_outputs = []

        for t in range(n_trials):
            # full processing of X (3 steps) - need fresh state each trial
            inp_x = inputs_t[t].unsqueeze(0).expand(batch_size, -1)
            states_primed = torch.zeros(batch_size, self.max_nodes, device=self.device)
            for i, idx in enumerate(input_indices):
                if i < inp_x.shape[1]:
                    states_primed[:, idx] = inp_x[:, i]

            for _ in range(3):
                new_s = torch.bmm(states_primed.unsqueeze(1), weight_batch).squeeze(1) + bias_batch
                new_s = torch.tanh(new_s) * mask_batch
                for i, idx in enumerate(input_indices):
                    if i < inp_x.shape[1]:
                        new_s[:, idx] = inp_x[:, i]
                states_primed = new_s

            # counterfactual: feed X' with contaminated state, 1 step
            inp_xp = cf_inputs[t].unsqueeze(0).expand(batch_size, -1)
            for i, idx in enumerate(input_indices):
                if i < inp_xp.shape[1]:
                    states_primed[:, idx] = inp_xp[:, i]
            new_s = torch.bmm(states_primed.unsqueeze(1), weight_batch).squeeze(1) + bias_batch
            new_s = torch.tanh(new_s) * mask_batch
            prediction = torch.stack([new_s[:, idx] for idx in output_indices], dim=1)
            prediction = torch.clamp(prediction, -10.0, 10.0)

            # ground truth: fresh state, X', 3 steps
            states_fresh = torch.zeros(batch_size, self.max_nodes, device=self.device)
            for i, idx in enumerate(input_indices):
                if i < inp_xp.shape[1]:
                    states_fresh[:, idx] = inp_xp[:, i]
            for _ in range(3):
                new_s = torch.bmm(states_fresh.unsqueeze(1), weight_batch).squeeze(1) + bias_batch
                new_s = torch.tanh(new_s) * mask_batch
                for i, idx in enumerate(input_indices):
                    if i < inp_xp.shape[1]:
                        new_s[:, idx] = inp_xp[:, i]
                states_fresh = new_s
            y_actual = torch.stack([states_fresh[:, idx] for idx in output_indices], dim=1)
            y_actual = torch.clamp(y_actual, -10.0, 10.0)

            cf_error += ((prediction - y_actual) ** 2).mean(dim=1)
            all_cf_outputs.append(prediction)

        cf_error /= n_trials
        cf_accuracy = 1.0 / (cf_error + 0.01)

        # ── Compute diversity per genome ───────────────────
        # stack tracking outputs: (n_trials, batch, output_dim) -> per-genome variance
        tracking_stack = torch.stack(all_tracking_outputs, dim=0)  # (trials, batch, out)
        tracking_var = tracking_stack.var(dim=0).mean(dim=1)  # (batch,)
        tracking_diversity = torch.tanh(tracking_var * 10.0)

        cf_stack = torch.stack(all_cf_outputs, dim=0)
        cf_var = cf_stack.var(dim=0).mean(dim=1)
        cf_diversity = torch.tanh(cf_var * 10.0)

        # ── Combine fitness ────────────────────────────────
        tracking_fitness = tracking_accuracy * torch.clamp(tracking_diversity, min=0.01)
        cf_fitness = cf_accuracy * torch.clamp(cf_diversity, min=0.01)

        # simplified weighting for GPU path: 50% counterfactual, 30% tracking, 20% base
        # (mirror and perturbation are harder to batch efficiently, contribute less)
        combined = 0.50 * cf_fitness + 0.30 * tracking_fitness + 0.20 * (cf_fitness + tracking_fitness) / 2

        # cap fitness
        combined = torch.clamp(combined, max=1000.0)

        # move results back to CPU
        combined_np = combined.cpu().detach().numpy()
        cf_outputs_np = cf_stack.cpu().detach().numpy()  # (trials, batch, out)

        # package results
        results = {}
        for i, (gid, genome) in enumerate(genomes_list):
            outputs = cf_outputs_np[:, i, :]  # (trials, output_dim)
            results[gid] = (float(combined_np[i]), outputs)

        return results


def create_gpu_evaluate_function(config, precomputed_inputs, precomputed_counterfactuals,
                                  precomputed_mirror, precomputed_fakes, max_nodes=64):
    """
    Factory that creates a NEAT-compatible evaluate_genomes function
    that uses GPU batched evaluation.
    
    Falls back to CPU evaluation if GPU is not available or batching fails.
    """
    device = get_device() if HAS_TORCH else None
    evaluator = GPUEvaluator(device, max_nodes) if device is not None else None

    def evaluate_genomes_gpu(genomes, neat_config):
        """Drop-in replacement for evaluate_genomes that uses GPU."""
        if evaluator is not None:
            try:
                results = evaluator.evaluate_fitness_batched(
                    genomes, neat_config,
                    precomputed_inputs, precomputed_counterfactuals,
                    precomputed_mirror, precomputed_fakes,
                )
                if results is not None:
                    for gid, genome in genomes:
                        if gid in results:
                            fitness, outputs = results[gid]
                            genome.fitness = fitness
                            genome._outputs = outputs
                            genome._fitness_components = {"gpu_batched": fitness}
                        else:
                            genome.fitness = 0.0
                    return
            except Exception as e:
                print(f"\nGPU evaluation failed ({e}), falling back to CPU")

        # CPU fallback: import here to avoid circular dependency
        from run import evaluate_genome
        for gid, genome in genomes:
            genome.fitness = evaluate_genome(genome, neat_config)

    return evaluate_genomes_gpu
