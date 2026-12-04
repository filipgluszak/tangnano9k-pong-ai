// Small neural network that learns, on the FPGA, to predict where the
// falling ball will cross the paddle line.
//
// Network: 3 inputs (ball x, ball y, ball dx) + bias
//          -> 12 hidden neurons (leaky ReLU) -> 1 output (landing x)
// Numbers: 16-bit fixed point with 13 fraction bits ("Q13", 1.0 = 8192).
//          Weights are kept with 8 extra fraction bits (24-bit) so that the
//          tiny learning updates are not lost to rounding.
// Learning: plain backpropagation / stochastic gradient descent,
//          learning rate 1/128, on samples drawn at random from a replay
//          buffer of the last 1024 snapshots. The labels come from the game
//          itself: when a ball reaches the paddle line, the place it crossed
//          is the right answer for every snapshot taken on its way down.
// Hardware: one 16x16 multiplier, time-shared. One training step takes
//          ~600 clock cycles; inference ~280 cycles.
//
// Tuned with a bit-accurate C model first (H=12, LR=7, 16 steps per frame:
// the AI goes from ~4/10 to ~10/10 hits in about 2-3 minutes).

module nn_engine #(
    parameter H   = 12,          // hidden neurons (max 12 with this memory map)
    parameter LR  = 7,           // learning rate = 2^-LR
    parameter SPF = 16           // training steps per video frame
) (
    input  wire               clk,
    input  wire               frame_tick,     // refills the training budget
    input  wire               train_en,       // demo running and learning not paused
    // current ball state (pixels)
    input  wire signed [12:0] in_bx, in_by, in_dx,
    input  wire               infer_req,      // predict for in_* (1-clock pulse)
    output reg  signed [15:0] pred = 0,       // predicted landing, Q13 of (x-640)/512
    output reg                pred_valid = 0, // 1-clock pulse
    // training data collection
    input  wire               snap_req,       // remember in_* as a training input
    input  wire               land_req,       // ball crossed the paddle line at land_x
    input  wire signed [12:0] land_x,
    input  wire               clear_req,      // forget unfinished snapshots
    // for the screen
    output reg  [19:0]        steps_k = 0,    // training steps / 1000, 5 BCD digits
    input  wire [5:0]         heat_addr,
    output wire [3:0]         heat_val        // {sign, 3-bit size} of a weight
);
    localparam signed [15:0] ONE = 16'sd8192;

    // ---------------- inputs scaled to about -1..+1 ----------------
    wire signed [15:0] f0 = (in_bx - 13'sd640) <<< 4;     // (x - 640) / 512
    wire signed [15:0] f1 = (in_by - 13'sd360) <<< 4;     // (y - 360) / 512
    wire signed [15:0] f2 = in_dx <<< 10;                 // dx / 8

    // ---------------- weight memory: 64 x 24 bit ----------------
    // address j*4+i : hidden neuron j, input i (i = 3 is its bias)
    // address 48+j  : output weight of hidden neuron j
    // address 63    : output bias
    reg  [23:0] wmem [0:63];
    reg  [23:0] wq = 0;
    reg         wwe = 0;
    reg  [5:0]  wwa = 0;
    reg  [23:0] wwd = 0;
    wire [5:0]  wra;
    always @(posedge clk) begin
        if (wwe) wmem[wwa] <= wwd;
        wq <= wmem[wra];
    end

    // small copy of every weight for the heat map: sign + size 0..7
    reg [3:0] shadow [0:63];
    wire signed [15:0] wwd16 = wwd[23:8];
    wire [15:0] wabs = wwd16[15] ? -wwd16 : wwd16;
    wire [2:0]  wmag = (wabs[15:11] > 7) ? 3'd7 : wabs[13:11];
    always @(posedge clk) if (wwe) shadow[wwa] <= {wwd16[15], wmag};
    assign heat_val = shadow[heat_addr];

    // ---------------- replay buffer: 1024 x {x0, x1, x2, target} ----------------
    reg [63:0] rmem [0:1023];
    reg [63:0] rq = 0;
    reg [9:0]  rra = 0;
    reg        rwe = 0;
    reg [9:0]  rwa = 0;
    reg [63:0] rwd = 0;
    always @(posedge clk) begin
        if (rwe) rmem[rwa] <= rwd;
        rq <= rmem[rra];
    end

    // snapshots of the current fall, waiting for their label
    reg [47:0] pmem [0:31];
    reg [47:0] pq = 0;
    reg [4:0]  pra = 0;
    always @(posedge clk) pq <= pmem[pra];

    reg  [5:0]  pn = 0;          // snapshots waiting
    reg  [10:0] rn = 0;          // replay entries filled (max 1024)
    reg  [9:0]  wp = 0;          // replay write position
    reg         copying = 0;
    reg  [1:0]  cph = 0;
    reg  [5:0]  ck = 0;
    reg         ck_last = 0;
    reg         pn_empty = 1, pn_full = 0;
    reg  signed [15:0] ctarget = 0;

    always @(posedge clk) begin
        rwe <= 1'b0;
        if (clear_req) begin
            pn <= 0; copying <= 1'b0; pn_empty <= 1'b1; pn_full <= 1'b0;
        end else if (copying) begin
            // copy pending snapshot ck (+ label) into the replay buffer
            case (cph)
                2'd0: begin pra <= ck[4:0]; cph <= 2'd1; end
                2'd1: begin cph <= 2'd2; ck_last <= (ck + 1'b1 == pn); end  // pq <= pmem[pra]
                default: begin
                    rwe <= 1'b1; rwa <= wp; rwd <= {pq, ctarget};
                    wp  <= wp + 1'b1;
                    if (rn != 1024) rn <= rn + 1'b1;
                    cph <= 2'd0;
                    if (ck_last) begin copying <= 1'b0; pn <= 0; pn_empty <= 1'b1; pn_full <= 1'b0; end
                    else ck <= ck + 1'b1;
                end
            endcase
        end else if (land_req) begin
            if (!pn_empty) begin
                copying <= 1'b1; ck <= 0; cph <= 2'd0;
                ctarget <= (land_x - 13'sd640) <<< 4;
            end
        end else if (snap_req && !pn_full) begin
            pmem[pn[4:0]] <= {f0, f1, f2};
            pn <= pn + 1'b1; pn_empty <= 1'b0; pn_full <= (pn == 6'd31);
        end
    end

    // ---------------- random numbers ----------------
    reg [15:0] lfsr = 16'hACE1;
    always @(posedge clk) lfsr <= {lfsr[0] ^ lfsr[2] ^ lfsr[3] ^ lfsr[5], lfsr[15:1]};

    // pick a random filled replay entry: mask to the next power of two, retry if too big
    wire [9:0] rmask_w = (rn > 512) ? 10'h3FF : (rn > 256) ? 10'h1FF : (rn > 128) ? 10'h0FF :
                       (rn > 64)  ? 10'h07F : (rn > 32)  ? 10'h03F : (rn > 16)  ? 10'h01F :
                       (rn > 8)   ? 10'h00F : (rn > 4)   ? 10'h007 : (rn > 2)   ? 10'h003 :
                       (rn > 1)   ? 10'h001 : 10'h000;
    reg  [9:0] rmask = 0, rpk = 0, rpick = 0;
    reg        rpk_ok = 0;
    always @(posedge clk) begin                     // pipelined: mask, pick, range check
        rmask  <= rmask_w;
        rpk    <= lfsr[9:0] & rmask;
        rpick  <= rpk;
        rpk_ok <= (rn != 0) && ({1'b0, rpk} < rn);
    end

    // ---------------- fixed-point helpers ----------------
    // saturate: fits if all bits above the top kept bit equal the sign
    function signed [15:0] sat16(input signed [39:0] v);
        sat16 = ((&v[39:15]) | ~(|v[39:15])) ? v[15:0] : (v[39] ? 16'sh8000 : 16'sh7FFF);
    endfunction
    function signed [23:0] sat24(input signed [39:0] v);
        sat24 = ((&v[39:23]) | ~(|v[39:23])) ? v[23:0] : (v[39] ? 24'sh800000 : 24'sh7FFFFF);
    endfunction

    // ---------------- the compute engine ----------------
    localparam S_INIT = 0,  S_IDLE = 1,  S_RD0 = 2,  S_RD1 = 3,
               S_F0   = 4,  S_F1   = 5,  S_F2  = 6,  S_F3  = 7,  S_FH = 8,  S_FH2 = 9,
               S_O0   = 10, S_O1   = 11, S_O2  = 12, S_O3  = 13, S_OF = 14, S_OF2 = 15,
               S_B0   = 16, S_B1   = 17, S_B2  = 18,
               S_J0   = 19, S_J1   = 20, S_J2  = 21, S_J3  = 22, S_J4 = 23, S_J5 = 24,
               S_I0   = 25, S_I1   = 26, S_I2  = 27, S_I3  = 28, S_I4 = 29, S_DONE = 30;

    (* fsm_encoding = "one-hot" *) reg [4:0]  st = S_INIT;
    reg        training = 0;                   // 1 = training step, 0 = inference
    reg [3:0]  j = 0;
    reg [1:0]  i = 0;
    reg [9:0]  init_n = 0;                     // weight init: 64 weights x 16 clocks
    reg        infer_pend = 0;
    reg [4:0]  budget = 0;
    reg [9:0]  sub_k = 0;                      // steps below 1000

    reg signed [15:0] x0 = 0, x1 = 0, x2 = 0, tgt = 0;
    reg signed [15:0] hval [0:H-1];
    reg [H-1:0]       hpos = 0;
    reg signed [39:0] acc = 0;
    reg signed [15:0] ma = 0, mb = 0;
    reg signed [31:0] prod = 0;
    reg signed [15:0] e = 0, d = 0;
    reg               hpj = 0;     // hpos[j], registered
    reg signed [23:0] wfull = 0;
    reg signed [15:0] zr = 0;                  // saturated sum, one step before use
    reg               hwe = 0, hpn = 0;
    reg        [3:0]  hjw = 0;
    reg signed [15:0] hnew = 0;
    always @(posedge clk) if (hwe) begin hval[hjw] <= hnew; hpos[hjw] <= hpn; end
    reg signed [39:0] u = 0;                   // weight change, one step before use

    always @(posedge clk) prod <= ma * mb;     // the one multiplier

    wire signed [15:0] xi = (i == 0) ? x0 : (i == 1) ? x1 : (i == 2) ? x2 : ONE;
    // operands picked one clock ahead (j and i are set a step before they are used)
    reg signed [15:0] xi_r = 0, hj_r = 0;
    always @(posedge clk) begin
        xi_r <= xi;
        hj_r <= (j == H) ? ONE : hval[j];
    end
    wire signed [15:0] wq16 = wq[23:8];        // weight as Q13

    // read address, set one step ahead of every read (wq follows one clock later)
    reg [5:0] wra_r = 0;
    assign wra = wra_r;

    // rounding right shift
    function signed [39:0] rsh(input signed [39:0] v, input integer n);
        rsh = (v + (40'sd1 <<< (n - 1))) >>> n;
    endfunction

    wire signed [15:0] lv = lfsr;              // for random initial weights

    // short power-on reset, so the (one-hot) state machine starts in S_INIT
    reg [3:0] por = 0;
    reg       rst = 1'b1;
    always @(posedge clk) begin
        if (~&por) por <= por + 1'b1;
        rst <= ~&por;
    end

    always @(posedge clk) begin
        wwe        <= 1'b0;
        hwe        <= 1'b0;
        pred_valid <= 1'b0;
        if (infer_req) infer_pend <= 1'b1;
        if (frame_tick) budget <= train_en ? SPF : 0;

        case (st)
            // ---- power-up: random small weights ----
            S_INIT: begin
                init_n <= init_n + 1'b1;
                if (init_n[3:0] == 4'hF) begin
                    wwe <= 1'b1;
                    wwa <= init_n[9:4];
                    if (init_n[9:4] < 48)        wwd <= {{3{lv[15]}}, lv, 5'b0};   // about +-0.5
                    else if (init_n[9:4] < 60)   wwd <= {{4{lv[15]}}, lv, 4'b0};   // about +-0.25
                    else                         wwd <= 24'd0;
                    if (init_n[9:4] == 63) st <= S_IDLE;
                end
            end

            S_IDLE: begin
                if (infer_pend) begin
                    infer_pend <= 1'b0;
                    training <= 1'b0;
                    x0 <= f0; x1 <= f1; x2 <= f2;
                    j <= 0; i <= 0; acc <= 0; wra_r <= 6'd0;
                    st <= S_F0;
                end else if (train_en && budget != 0 && rpk_ok && !copying) begin
                    rra <= rpick;
                    st  <= S_RD0;
                end
            end
            S_RD0: st <= S_RD1;                        // rq <= rmem[rra]
            S_RD1: begin
                x0 <= rq[63:48]; x1 <= rq[47:32]; x2 <= rq[31:16]; tgt <= rq[15:0];
                training <= 1'b1;
                j <= 0; i <= 0; acc <= 0; wra_r <= 6'd0;
                st <= S_F0;
            end

            // ---- forward: hidden neurons ----
            S_F0: st <= S_F1;                          // wq <= w[j*4+i]
            S_F1: begin ma <= wq16; mb <= xi_r; st <= S_F2; end
            S_F2: st <= S_F3;                          // prod <= w * x
            S_F3: begin
                acc <= acc + prod;
                if (i == 3) st <= S_FH;
                else begin i <= i + 1'b1; wra_r <= {j, i + 2'd1}; st <= S_F0; end
            end
            S_FH: begin zr <= sat16(acc >>> 13); st <= S_FH2; end
            S_FH2: begin
                hwe  <= 1'b1;                          // stored one clock later
                hjw  <= j;
                hnew <= zr[15] ? (zr >>> 3) : zr;      // leaky ReLU
                hpn  <= !zr[15] && (zr != 0);
                acc <= 0; i <= 0;
                if (j == H - 1) begin j <= 0; wra_r <= 6'd48; st <= S_O0; end
                else begin j <= j + 1'b1; wra_r <= {j + 4'd1, 2'd0}; st <= S_F0; end
            end

            // ---- forward: output ----
            S_O0: st <= S_O1;
            S_O1: begin ma <= wq16; mb <= hj_r; st <= S_O2; end
            S_O2: st <= S_O3;
            S_O3: begin
                acc <= acc + prod;
                if (j == H) st <= S_OF;
                else begin
                    j <= j + 1'b1;
                    wra_r <= (j == H - 1) ? 6'd63 : 6'd49 + j;
                    st <= S_O0;
                end
            end
            S_OF: begin zr <= sat16(acc >>> 13); st <= S_OF2; end
            S_OF2: begin
                if (!training) begin
                    pred <= zr; pred_valid <= 1'b1;
                    st <= S_IDLE;
                end else begin
                    e  <= sat16(zr - tgt);             // error
                    wra_r <= 6'd63;
                    st <= S_B0;
                end
            end

            // ---- backward: output bias ----
            S_B0: begin u <= rsh($signed({e, 8'b0}), LR); st <= S_B1; end   // wq <= b2
            S_B1: begin wfull <= wq; st <= S_B2; end
            S_B2: begin
                wwe <= 1'b1; wwa <= 6'd63;
                wwd <= sat24(wfull - u);
                j <= 0; wra_r <= 6'd48;
                st <= S_J0;
            end

            // ---- backward: per hidden neuron ----
            S_J0: st <= S_J1;                          // wq <= w2[j]
            S_J1: begin wfull <= wq; ma <= wq16; mb <= e; st <= S_J2; end
            S_J2: begin ma <= e; mb <= hj_r; hpj <= hpos[j]; st <= S_J3; end      // prod = w2 * e
            S_J3: begin : delta_calc
                reg signed [39:0] dd;
                dd = prod >>> 13;
                if (!hpj) dd = dd >>> 3;           // leaky ReLU slope
                d  <= sat16(dd);
                st <= S_J4;                            // prod = e * h
            end
            S_J4: begin u <= rsh(prod, 5 + LR); st <= S_J5; end
            S_J5: begin
                wwe <= 1'b1; wwa <= 6'd48 + j;
                wwd <= sat24(wfull - u);
                i <= 0; wra_r <= {j, 2'd0};
                st <= S_I0;
            end
            S_I0: st <= S_I1;                          // wq <= w1[j][i]
            S_I1: begin wfull <= wq; ma <= d; mb <= xi_r; st <= S_I2; end
            S_I2: st <= S_I3;                          // prod = d * x
            S_I3: begin u <= rsh(prod, 5 + LR); st <= S_I4; end
            S_I4: begin
                wwe <= 1'b1; wwa <= {j, i};
                wwd <= sat24(wfull - u);
                if (i == 3) begin
                    if (j == H - 1) st <= S_DONE;
                    else begin j <= j + 1'b1; wra_r <= 6'd49 + j; st <= S_J0; end
                end else begin
                    i <= i + 1'b1; wra_r <= {j, i + 2'd1}; st <= S_I0;
                end
            end

            S_DONE: begin
                if (budget != 0) budget <= budget - 1'b1;
                // count steps in thousands (BCD)
                if (sub_k == 999) begin
                    sub_k <= 0;
                    steps_k <= bcd_inc(steps_k);
                end else begin
                    sub_k <= sub_k + 1'b1;
                end
                st <= S_IDLE;
            end
            default: st <= S_IDLE;
        endcase
        if (rst) st <= S_INIT;              // overrides only the state
    end

    function [19:0] bcd_inc(input [19:0] v);
        integer k; reg carry; reg [19:0] r;
        begin
            r = v; carry = 1'b1;
            for (k = 0; k < 5; k = k + 1) begin
                if (carry) begin
                    if (r[4*k +: 4] == 9) r[4*k +: 4] = 0;
                    else begin r[4*k +: 4] = r[4*k +: 4] + 1'b1; carry = 1'b0; end
                end
            end
            bcd_inc = (v == 20'h99999) ? v : r;
        end
    endfunction
endmodule
