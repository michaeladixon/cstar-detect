
import json
from signal_analysis import print_signal_report
with open('results/signal_metrics.json') as f:
    metrics = json.load(f)
for m in metrics:
    gen = m['generation']
    pred = m['predictability_above_chance']
    listen = m['listener_sensitivity']
    mi = m['signal_world_mi']
    trend = m['entropy_trend']
    print(f'Gen {gen:>4d} | above_chance:{pred:.3f} | listen:{listen:.3f} | world_mi:{mi:.3f} | entropy_trend:{trend:+.3f}')