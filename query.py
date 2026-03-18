import sqlite3
conn = sqlite3.connect('cstar_data.db')
rid = conn.execute('SELECT MAX(run_id) FROM runs').fetchone()[0]
run = conn.execute('SELECT notes, started_at FROM runs WHERE run_id=?', (rid,)).fetchone()

# current generation
cur = conn.execute('''
    SELECT generation, best_fitness, best_genome_nodes, best_genome_connections
    FROM generations WHERE run_id=? ORDER BY generation DESC LIMIT 1
''', (rid,)).fetchone()

# latest metrics (every 5 gens)
met = conn.execute('''
    SELECT generation, fractal_dim, r_score, entropy_ratio
    FROM generations WHERE run_id=? AND fractal_dim IS NOT NULL
    ORDER BY generation DESC LIMIT 1
''', (rid,)).fetchone()

# peaks
peaks = conn.execute('''
    SELECT MAX(best_fitness), MAX(fractal_dim), MAX(r_score), MAX(entropy_ratio)
    FROM generations WHERE run_id=?
''', (rid,)).fetchone()

# anomaly count
anom = conn.execute('SELECT COUNT(*) FROM anomalies WHERE run_id=?', (rid,)).fetchone()[0]

# r > 0 count
r_alive = conn.execute('''
    SELECT COUNT(*) FROM generations WHERE run_id=? AND r_score > 0
''', (rid,)).fetchone()[0]

import time
elapsed = time.time() - run[1]
hrs = elapsed / 3600

print(f'Run #{rid}: {run[0]}')
print(f'Elapsed: {hrs:.1f}h')
print(f'Current: gen {cur[0]} | fit:{cur[1]:.1f} | {cur[2]}n/{cur[3]}c')
if met:
    print(f'Metrics: gen {met[0]} | f:{met[1] or 0:.3f} | r:{met[2] or 0:.3f} | E:{met[3] or 0:.3f}')
print(f'Peaks:   fit:{peaks[0] or 0:.1f} | f:{peaks[1] or 0:.3f} | r:{peaks[2] or 0:.3f} | E:{peaks[3] or 0:.3f}')
print(f'Anomalies: {anom} | Gens with r>0: {r_alive}')