"""GPU-event timing for matched hot graphs; caller owns device selection and checks."""


def capture_graph(torch, call, expected, calls):
    for _ in range(5):
        call()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for _ in range(calls):
            result = call()
    for _ in range(7):
        graph.replay()
    torch.cuda.synchronize()
    torch.testing.assert_close(result, expected, atol=0, rtol=0)
    return graph


def measure_graphs(torch, graphs, providers, calls, rounds):
    """Rotate provider positions, warming its own graph before each timed sample.

    Events and replay use the current stream. The untimed replay precedes the
    start event in stream order; only the second replay contributes to latency.
    Every provider receives exactly one sample per round, enabling paired ratios.
    """
    events = {p: (torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
              for p in providers}
    samples = {p: [] for p in providers}
    orders = []
    for round_index in range(rounds):
        shift = round_index % len(providers)
        order = providers[shift:] + providers[:shift]
        orders.append(order)
        for provider in order:
            graph = graphs[provider]
            start, end = events[provider]
            graph.replay()
            start.record()
            graph.replay()
            end.record()
            end.synchronize()
            samples[provider].append(start.elapsed_time(end) * 1000 / calls)
    return samples, orders
