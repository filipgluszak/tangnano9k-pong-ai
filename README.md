# Tang Nano 9K Pong with a self-learning AI

A paddle-and-ball game for the [Sipeed Tang Nano 9K](https://wiki.sipeed.com/hardware/en/tang/Tang-Nano-9K/Nano-9K.html) FPGA board, output over **HDMI at 1280×720 (720p) with sound**, plus a demo mode in which a **small neural network learns to play, in hardware, on the FPGA itself**.

Pure digital logic: no CPU, no soft core, no frame buffer. Every pixel is computed on the fly at 74.25 MHz.

![AI learning](docs/hd_demo_learning.png)

## Features

- **720p HDMI with audio**: hand-written TMDS encoder and HDMI data islands (audio sample packets, audio clock regeneration, AVI and Audio InfoFrames), 48 kHz 16-bit sound.
- **The game**: move the paddle with the two on-board buttons, score a point per hit (up to 999), 3 balls per game, pause, game over and restart. Beeps for wall, paddle and miss.
- **AI demo mode**: after 10 s without a button press, a neural network takes over the paddle and learns to predict where the ball will land. It starts out clumsy and reaches ~10/10 hits within a few minutes.
- **Learning visualised live**: hit-rate bars (the learning curve), prediction-error bars, a heat map of all the network's weights, the predicted landing spot and a training-step counter.

## The neural network ([`nn.v`](nn.v))

| | |
|---|---|
| Network | 3 inputs (ball x, ball y, ball dx) + bias → 12 hidden neurons (leaky ReLU) → 1 output (landing x) |
| Numbers | 16-bit fixed point, Q13; weights kept at 24 bits so tiny updates aren't lost to rounding |
| Learning | Backpropagation / SGD, learning rate 1/128, samples drawn at random from a 1024-entry replay buffer |
| Labels | Come from the game itself: where the ball crosses the paddle line is the answer for every snapshot taken on its way down |
| Hardware | One time-shared 16×16 multiplier; a training step takes ~600 clocks, an inference ~280; 16 training steps per video frame |

## Controls

**Game**

| Input | Action |
|---|---|
| S1 / S2 | Paddle right / left |
| Hold S1 + S2 for 1 s | Pause / resume |
| Any button after GAME OVER | New game |

**AI demo** (starts after 10 s idle)

| Input | Action |
|---|---|
| S1 + S2 together | Pause / resume learning |
| One button | Back to a normal game |

The network keeps what it learned until the board is powered off.

**LEDs**: in the game, the LED at a button's end blinks while it is held and all flash on a miss; in the demo, they show the latest hit rate.

## Build and flash

You need the open-source FPGA toolchain: [OSS CAD Suite](https://github.com/YosysHQ/oss-cad-suite-build) (Yosys, nextpnr-himbaechel, Apicula's `gowin_pack`, openFPGALoader).

```bash
source <path to oss-cad-suite>/environment
make          # build pong.fs (~30 s)
make load     # load into the FPGA's RAM (lost on power off)
make flash    # write to flash (survives power off)
```

A prebuilt `pong.fs` is attached to the [latest release](../../releases/latest) if you just want to flash it:

```bash
openFPGALoader -b tangnano9k -f pong.fs
```

Plug any HDMI monitor or TV into the board's HDMI port.

The build sets `--seed 4` for nextpnr: that placement meets the 74.25 MHz timing with margin (79 MHz). The warning *"Failed to route net 'hdmi.clk371' … using dedicated routing"* is expected and harmless.

## Files

| File | Contents |
|---|---|
| [`pong.v`](pong.v) | Top level: game logic, drawing, font, sound, demo mode and its displays |
| [`hdmi.v`](hdmi.v) | 720p timing, TMDS/TERC4 encoding, HDMI audio and InfoFrame packets, serialisers, PLL |
| [`nn.v`](nn.v) | The neural network: inference, backpropagation training, replay buffer |
| [`tangnano9k.cst`](tangnano9k.cst) | Pin constraints |
| [`docs/`](docs) | Screenshots rendered from simulation |

## Screenshots

| Learning paused | Game paused | Game over |
|---|---|---|
| ![](docs/hd_demo_paused.png) | ![](docs/hd_paused.png) | ![](docs/hd_over.png) |

## Credits

The HDMI packet layout follows the HDMI 1.x spec as implemented by the open-source [hdl-util/hdmi](https://github.com/hdl-util/hdmi) project.

## License

MIT, see [LICENSE](LICENSE).
