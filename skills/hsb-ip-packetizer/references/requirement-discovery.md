# Requirement Discovery

Use this when the Camera / Hardware ISP Quick Path does not resolve the request. Ask one question per turn, in this order, and skip facts the user or the def flow has already given:

1. `SENSOR_RX_IF_INST`. If it is zero or undefined, stop; no packetizer fields apply.
2. Each `SIF_RX_WIDTH[i]`, which is the packetizer `DIN_WIDTH`.
3. The RX index, the downstream consumer, and any current software conversion.
4. The intent for each interface: pass-through, rearrange, split, or duplicate.
5. The exact input and output layouts, compared against every live catalog entry.
6. When sizing matters: the boundary where the cadence restarts, with its bus-byte size, count per frame, rate, padding, and output copies.
7. For a transform with no catalog match: whether hardware is required (add a pattern) or not (bypass).

Stop once the layouts, boundary, widths, RX index, mode, and hardware need are known. Bypass needs no layouts.

Ask for data-shape facts, such as "How many virtual streams should RX0 split into?", not per-macro confirmations.
