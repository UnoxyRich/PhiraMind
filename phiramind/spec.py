"""The shared observation and prediction layout has no chart dependency."""

WIDTH, HEIGHT = 256, 144
ASPECT = WIDTH / HEIGHT
HISTORY = (-0.1, -0.05, 0.0)
STRIDE = 4
GRID_W = WIDTH // STRIDE
GRID_H = HEIGHT // STRIDE
TAP, HOLD, FLICK, DRAG, SUSTAIN = range(5)
NAMES = ("tap", "hold", "flick", "drag", "sustain")
# Output channels are center logit, 5 type logits and these 9 continuous fields.
DX, DY, TIME, TAIL, LAND_X, LAND_Y, SINE, COSINE, READY = range(6, 15)
CHANNELS = 15
