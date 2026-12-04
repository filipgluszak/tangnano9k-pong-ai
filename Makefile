# Usage (after: source <path to oss-cad-suite>/environment)
#   make         build pong.fs
#   make load    upload to FPGA RAM (lost on power off)
#   make flash   write to flash (survives power off)
#   make clean

TOP     = top
DEVICE  = GW1NR-LV9QN88PC6/I5
FAMILY  = GW1N-9C
CST     = tangnano9k.cst
SOURCES = pong.v hdmi.v nn.v

all: pong.fs

pong.json: $(SOURCES)
	yosys -q -p "read_verilog $(SOURCES); synth_gowin -top $(TOP) -json $@"

# --freq 74.25: all game logic runs on the 74.25 MHz pixel clock
# --seed 4: a placement that meets timing with margin (79 MHz)
pnr.json: pong.json $(CST)
	nextpnr-himbaechel -q --json pong.json --write $@ --device $(DEVICE) \
		--vopt family=$(FAMILY) --vopt cst=$(CST) --freq 74.25 --seed 4

pong.fs: pnr.json
	gowin_pack -d $(FAMILY) -o $@ pnr.json 2>/dev/null

load: pong.fs
	openFPGALoader -b tangnano9k pong.fs

flash: pong.fs
	openFPGALoader -b tangnano9k -f pong.fs

clean:
	rm -f pong.json pnr.json pong.fs

.PHONY: all load flash clean
