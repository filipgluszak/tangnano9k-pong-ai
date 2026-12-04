// Tang Nano 9K - single-player paddle & ball game on HDMI, 1280x720 (720p), with sound
// and a self-learning AI demo mode.
//
// GAME
//   S1 = paddle right, S2 = paddle left
//   Hold S1 + S2 together for 1 second = pause / resume.
//   Every paddle hit scores 1 point (shown top-left, up to 999).
//   3 balls per game (shown top-right). After the last one: GAME OVER,
//   then press any button to start a new game.
//
// DEMO (starts after 10 seconds without any button press)
//   The paddle is driven by a small neural network (nn.v) that learns, on the
//   FPGA, to predict where the ball will land. It starts out clumsy and gets
//   better. On screen:
//     HIT RATE  bars: hits out of every 10 balls (the learning curve)
//     ERROR     bars: how far off the first prediction of each ball was
//     WEIGHTS   heat map of the network: 12 columns = hidden neurons,
//               rows = weights for ball x, ball y, ball dx, bias, output
//               (orange = positive, blue = negative, brighter = bigger)
//     a cyan marker under the paddle line: where the network thinks the ball will land
//     AI LEARNING / AI PAUSED, and the number of training steps (thousands)
//   Press S1 + S2 together = pause / resume learning.
//   Press one button       = back to a normal game.
//   The network keeps what it learned until the board is powered off.
//
// LEDs: game - the LED at a button's end blinks while it is held, all flash on a miss;
//       demo - a bar showing the latest hit rate.
// Sounds: wall = low beep, paddle = high beep, miss = falling tone, pause = beep.
//         (The demo is silent.)
//
// Pure digital design: no CPU, no frame buffer.

module top (
    input  wire clk,          // 27 MHz
    input  wire btn1,         // S1, active low
    input  wire btn2,         // S2, active low
    output wire [5:0] led,    // active low
    output wire tmds_clk_p, tmds_clk_n,
    output wire tmds_d0_p, tmds_d0_n,
    output wire tmds_d1_p, tmds_d1_n,
    output wire tmds_d2_p, tmds_d2_n
);
    // ---------------- Video position ----------------
    wire pclk, locked;
    wire [10:0] hx;
    wire [9:0]  vy;
    video_timing vt (.pclk(pclk), .hx(hx), .vy(vy));

    // ---------------- Buttons (synchronised to the pixel clock) ----------------
    reg [1:0] s1 = 2'b11, s2 = 2'b11;
    always @(posedge pclk) begin
        s1 <= {s1[0], btn1};
        s2 <= {s2[0], btn2};
    end
    wire s1_down  = ~s1[1];
    wire s2_down  = ~s2[1];
    wire go_left  = s2_down;
    wire go_right = s1_down;
    wire any_down = s1_down | s2_down;
    wire both_down = s1_down & s2_down;

    // ---------------- Game constants (pixels) ----------------
    localparam W     = 1280;
    localparam H     = 720;
    localparam WALL  = 12;           // wall thickness (top, left, right)
    localparam BALL  = 16;           // ball size
    localparam PW    = 160;          // paddle width
    localparam PH    = 16;           // paddle height
    localparam PY    = 680;          // paddle top edge
    localparam PSPD  = 10;           // paddle speed, pixels per frame
    localparam XMIN  = WALL;
    localparam XMAX  = W - WALL;     // right wall's left edge
    localparam HOLD  = 60;           // frames both buttons must be held to pause
    localparam IDLE  = 600;          // frames without a button press before the demo starts

    localparam [1:0] PLAY = 2'd0, LOST = 2'd1, OVER = 2'd2;

    // ---------------- Game state ----------------
    // Positions are the top-left corner. Signed so the maths can go negative.
    reg signed [12:0] px = 560;                  // paddle x
    reg signed [12:0] bx = 632, by = 90;         // ball
    reg signed [12:0] dx = 5,   dy = 6;          // ball velocity, pixels per frame
    reg        [1:0]  state = PLAY;
    reg               paused = 1'b0;
    reg        [1:0]  balls = 3;                 // balls left, including the one in play
    reg        [3:0]  sc2 = 0, sc1 = 0, sc0 = 0; // score (demo: current rally) as 3 decimal digits
    reg        [5:0]  lost_timer = 0;            // frames left in the "missed" flash
    reg        [5:0]  frame = 0;                 // free-running frame counter
    reg               serve_right = 1'b0;        // alternate serve direction
    reg        [6:0]  hold_cnt = 0;              // frames both buttons held
    reg               hold_done = 1'b0;          // pause toggled for this hold
    reg               prev_any = 1'b0;           // a button was down last frame

    // demo mode
    reg               demo = 1'b0;
    reg               learn_paused = 1'b0;
    reg        [9:0]  idle_cnt = 0;              // frames since the last button press
    reg               sess = 1'b0;               // a button press is in progress (demo)
    reg               sess_both = 1'b0;          // ... and both buttons were down at some point
    reg               have_first = 1'b0;         // first prediction of this fall recorded
    reg signed [12:0] pred_first = 0;
    reg        [3:0]  blk_hits = 0, blk_balls = 0;
    reg        [39:0] hist_hits = 0;             // 20 x 4 bit, newest in the low bits
    reg        [139:0] hist_err = 0;             // 20 x 7 bit, newest in the low bits

    // One-clock sound / network triggers
    reg snd_wall = 0, snd_paddle = 0, snd_lost = 0;
    reg nn_snap = 0, nn_land = 0, nn_clear = 0;
    reg signed [12:0] nn_land_x = 0;

    // One update per frame, at the start of the blanking period (line 720).
    // Decoded one clock early and registered, so it is a clean flip-flop output.
    reg frame_tick = 0, frame_tick_d = 0;
    always @(posedge pclk) begin
        frame_tick   <= (hx == 1649) && (vy == H - 1);
        frame_tick_d <= frame_tick;
    end

    // ---------------- Random numbers (demo serves) ----------------
    reg [15:0] rng = 16'h1D2B;
    always @(posedge pclk) rng <= {rng[0] ^ rng[2] ^ rng[3] ^ rng[5], rng[15:1]};
    wire [10:0] rx_raw  = rng[10:0];
    reg  signed [12:0] rand_x = 300, rand_dx = 5;
    always @(posedge pclk) begin
        rand_x <= 13'sd100 + ((rx_raw >= 1064) ? rx_raw - 11'd1064 : rx_raw);
        case (rng[13:11])
            3'd0, 3'd6: rand_dx <= -13'sd8;   3'd1, 3'd7: rand_dx <= -13'sd5;
            3'd2:       rand_dx <= -13'sd3;   3'd3:       rand_dx <=  13'sd3;
            3'd4:       rand_dx <=  13'sd5;   default:    rand_dx <=  13'sd8;
        endcase
    end

    // ---------------- Neural network ----------------
    wire signed [15:0] nn_pred;
    wire               nn_valid;
    wire [19:0]        steps_k;
    wire [5:0]         heat_addr;
    wire [3:0]         heat_val;
    reg                nn_req = 0, nn_req_desc = 0;
    reg                pred_desc = 0;            // latest prediction was for a falling ball

    nn_engine #(.H(12), .LR(7), .SPF(16)) nn (
        .clk(pclk), .frame_tick(frame_tick), .train_en(demo && !learn_paused),
        .in_bx(bx), .in_by(by), .in_dx(dx),
        .infer_req(nn_req), .pred(nn_pred), .pred_valid(nn_valid),
        .snap_req(nn_snap), .land_req(nn_land), .land_x(nn_land_x), .clear_req(nn_clear),
        .steps_k(steps_k), .heat_addr(heat_addr), .heat_val(heat_val)
    );

    // Ask for a prediction right after each game update (the new state is ready)
    always @(posedge pclk) begin
        nn_req <= frame_tick_d && demo;
        if (frame_tick_d) nn_req_desc <= (dy > 0);
        if (nn_valid) pred_desc <= nn_req_desc;
    end

    // predicted landing in pixels, and where the AI wants the paddle
    reg signed [12:0] pred_px = 640, ai_tgt = 560, pred_l = 560, pm_lo = 634, pm_hi = 646;
    always @(posedge pclk) begin
        pred_px <= (nn_pred >>> 4) + 13'sd640;
        pred_l  <= pred_px - (PW/2 - BALL/2);
        pm_lo   <= pred_px - 13'sd6;
        pm_hi   <= pred_px + 13'sd6;
        ai_tgt  <= (pred_l < XMIN) ? XMIN : (pred_l > XMAX - PW) ? XMAX - PW : pred_l;
    end

    // ---- Game maths, worked out continuously in two pipeline stages ----
    // The state only changes once per frame, so by the time of the next
    // frame_tick these results are long settled.
    reg               f_ai = 0;
    reg signed [12:0] nbx = 0, nby = 0, hit = 0, pxl = 0, pxr = 0, perr = 0;
    always @(posedge pclk) begin
        nbx  <= bx + dx;                         // next ball position
        nby  <= by + dy;
        hit  <= (bx + BALL/2) - (px + PW/2);     // where the ball meets the paddle
        pxl  <= px - PSPD;                       // paddle moved left / right
        pxr  <= px + PSPD;
        perr <= pred_first - bx;                 // first prediction vs. actual landing
    end

    reg f_left = 0, f_right = 0, f_top = 0, f_cross = 0, f_onpad = 0, f_miss = 0;
    reg h1 = 0, h2 = 0, h3 = 0, h4 = 0, f_lclamp = 0, f_rclamp = 0;
    reg ai_l = 0, ai_r = 0, ai_lnear = 0, ai_rnear = 0;
    reg [6:0] err7 = 0;
    always @(posedge pclk) begin
        f_left   <= nbx <= XMIN;
        f_right  <= nbx >= XMAX - BALL;
        f_top    <= nby <= WALL;
        f_cross  <= (dy > 0) && (by <= PY - BALL) && (nby >= PY - BALL);
        f_onpad  <= (bx > px - BALL) && (bx < px + PW);
        f_miss   <= nby >= H;
        h1       <= hit < -50;
        h2       <= hit < -18;
        h3       <= hit <= 18;
        h4       <= hit <= 50;
        f_lclamp <= pxl < XMIN;
        f_rclamp <= pxr > XMAX - PW;
        ai_l     <= ai_tgt < px;                 // AI wants to go left
        ai_r     <= ai_tgt > px;
        ai_lnear <= ai_tgt >= pxl;               // ... and gets there this frame
        ai_rnear <= ai_tgt <= pxr;
        f_ai     <= pred_desc && (dy > 0);
        err7     <= (perr >= 320 || perr <= -320) ? 7'd79 : (perr[12] ? -perr : perr) >>> 2;
    end

    // ---- stage 3: the plan for the next frame update ----
    // Everything the frame update needs is decided here, one clock at a time,
    // so that at frame_tick the registers only have to take the planned values.
    reg               q_over = 0, q_restart = 0, q_active = 0, q_lost = 0, q_lost_end = 0;
    reg               q_padhit = 0, q_miss = 0, q_wall = 0, q_ai = 0;
    reg               q_snap = 0, q_first = 0, q_blkend = 0;
    reg        [3:0]  q_hits = 0;
    reg signed [12:0] q_px = 560, q_bx = 0, q_by = 0, q_dx = 0, q_dy = 0;
    always @(posedge pclk) begin
        q_over     <= !demo && (state == OVER);
        q_restart  <= any_down && !prev_any;
        q_active   <= demo || !paused;
        q_lost     <= (state == LOST);
        q_lost_end <= (lost_timer == 0);
        q_ai       <= pred_desc && (dy > 0);
        q_snap     <= (dy > 0) && (frame[1:0] == 2'b00) && (by < PY - BALL);
        q_first    <= (dy > 0) && !have_first && pred_desc;
        q_blkend   <= (blk_balls == 9);
        q_hits     <= blk_hits + f_onpad;
        // paddle
        if (demo)
            q_px <= !f_ai ? px :
                    ai_l ? (ai_lnear ? ai_tgt : pxl) :
                    ai_r ? (ai_rnear ? ai_tgt : pxr) : px;
        else
            q_px <= (go_left && !go_right) ? (f_lclamp ? XMIN : pxl) :
                    (go_right && !go_left) ? (f_rclamp ? XMAX - PW : pxr) : px;
        // ball
        q_bx     <= f_left ? XMIN : f_right ? XMAX - BALL : nbx;
        q_wall   <= f_left || f_right || f_top;
        q_padhit <= !f_top && f_cross && f_onpad;
        q_miss   <= !f_top && !(f_cross && f_onpad) && f_miss;
        q_by     <= f_top ? WALL : (f_cross && f_onpad) ? PY - BALL : f_miss ? H : nby;
        q_dy     <= (f_top || (f_cross && f_onpad)) ? -dy : dy;
        q_dx     <= (!f_top && f_cross && f_onpad) ?
                        (h1 ? -13'sd8 : h2 ? -13'sd5 : h3 ? ((dx < 0) ? -13'sd3 : 13'sd3) : h4 ? 13'sd5 : 13'sd8) :
                    (f_left || f_right) ? -dx : dx;
    end

    task serve;
        begin
            bx          <= W/2 - BALL/2;
            by          <= 90;
            dx          <= serve_right ? 13'sd5 : -13'sd5;
            dy          <= 6;
            serve_right <= ~serve_right;
        end
    endtask

    task serve_demo;            // random position and angle, for varied training data
        begin
            bx <= rand_x;
            by <= 90;
            dx <= rand_dx;
            dy <= 6;
        end
    endtask

    task new_game;
        begin
            state <= PLAY;
            balls <= 3;
            sc2 <= 0; sc1 <= 0; sc0 <= 0;
            serve;
        end
    endtask

    task score_up;              // +1, decimal digits, stops at 999
        begin
            if (!(sc2 == 9 && sc1 == 9 && sc0 == 9)) begin
                if (sc0 == 9) begin
                    sc0 <= 0;
                    if (sc1 == 9) begin sc1 <= 0; sc2 <= sc2 + 1'b1; end
                    else sc1 <= sc1 + 1'b1;
                end else begin
                    sc0 <= sc0 + 1'b1;
                end
            end
        end
    endtask

    // ---- buttons, pause and demo switching (once per frame) ----
    reg go_demo = 0, go_game = 0;               // one-clock requests to the game update
    reg idle_last = 0, idle_full = 0, hold_last = 0;
    reg t_hold = 0, t_both = 0, t_toggle = 0, t_play = 0;
    always @(posedge pclk) begin                // precomputed compares (inputs change once per frame)
        idle_last <= (idle_cnt == IDLE - 1);
        idle_full <= (idle_cnt == IDLE);
        hold_last <= (hold_cnt == HOLD - 1);
        t_hold    <= demo && any_down;
        t_both    <= demo && both_down;
        t_toggle  <= demo && !any_down && sess && sess_both;
        t_play    <= demo && !any_down && sess && !sess_both;
    end
    always @(posedge pclk) begin
        go_demo <= 1'b0; go_game <= 1'b0; snd_wall <= 1'b0;
        if (frame_tick) begin
            prev_any <= any_down;
            if (any_down) idle_cnt <= 0;
            else if (!idle_full) idle_cnt <= idle_cnt + 1'b1;

            if (demo) begin
                // act when all buttons are released: both = learning pause, one = play
                if (t_hold) sess <= 1'b1;
                if (t_both) sess_both <= 1'b1;
                if (t_toggle || t_play) begin sess <= 1'b0; sess_both <= 1'b0; end
                if (t_toggle) learn_paused <= ~learn_paused;
                if (t_play) begin go_game <= 1'b1; idle_cnt <= 0; end
            end else begin
                // long press on both buttons: pause / resume the game
                if (both_down) begin
                    if (!hold_done) begin
                        if (hold_last) begin
                            hold_done <= 1'b1;
                            if (state != OVER) begin
                                paused   <= ~paused;
                                snd_wall <= 1'b1;
                            end
                        end else begin
                            hold_cnt <= hold_cnt + 1'b1;
                        end
                    end
                end else begin
                    hold_cnt  <= 0;
                    hold_done <= 1'b0;
                end
                // nobody playing for 10 seconds: start the demo
                if (idle_last && !any_down && !paused) begin
                    go_demo <= 1'b1;
                    learn_paused <= 1'b0;
                    sess <= 1'b0; sess_both <= 1'b0;
                end
            end
        end
        if (go_game) paused <= 1'b0;
    end

    // ---- the game update: apply the plan, once per frame ----
    always @(posedge pclk) begin
        snd_paddle <= 0; snd_lost <= 0;
        nn_clear <= 0;

        if (go_demo) begin
            // one clock after frame_tick: switch into the demo
            demo <= 1'b1;
            state <= PLAY;
            sc2 <= 0; sc1 <= 0; sc0 <= 0;
            nn_clear <= 1'b1;
            serve_demo;
        end else if (go_game) begin
            demo <= 1'b0;
            nn_clear <= 1'b1;
            new_game;
        end else if (frame_tick) begin
            frame <= frame + 1'b1;

            if (q_over) begin
                if (q_restart) new_game;           // game over: a new press starts a new game
            end else if (q_active) begin
                px <= q_px;

                if (q_lost) begin
                    // ---- missed: wait, then serve or end the game ----
                    if (q_lost_end) begin
                        if (demo) begin state <= PLAY; serve_demo; end
                        else if (balls == 0) state <= OVER;
                        else begin state <= PLAY; serve; end
                    end else begin
                        lost_timer <= lost_timer - 1'b1;
                    end
                end else begin
                    // ---- ball ----
                    bx <= q_bx;  by <= q_by;
                    dx <= q_dx;  dy <= q_dy;
                    if (q_padhit) begin
                        score_up;
                        if (!demo) snd_paddle <= 1'b1;
                    end
                    if (q_miss) begin
                        state <= LOST;
                        if (demo) begin
                            lost_timer <= 30;      // half a second
                            sc2 <= 0; sc1 <= 0; sc0 <= 0;
                        end else begin
                            balls      <= balls - 1'b1;
                            lost_timer <= 60;      // 1 second at 60 frames/s
                            snd_lost   <= 1'b1;
                        end
                    end
                end
            end
        end
    end

    // ---- demo statistics and training data (flat enables, decided ahead) ----
    reg s_snap = 0, s_first = 0, s_land = 0, s_err = 0, s_blk = 0;
    always @(posedge pclk) begin
        s_snap  <= demo && !q_lost && q_snap;
        s_first <= demo && !q_lost && q_first;
        s_land  <= demo && !q_lost && f_cross;
        s_err   <= demo && !q_lost && f_cross && have_first;
        s_blk   <= q_blkend;
    end
    always @(posedge pclk) begin
        nn_snap <= 1'b0; nn_land <= 1'b0;
        if (go_demo) begin
            have_first <= 1'b0;
        end else if (frame_tick) begin
            if (s_snap) nn_snap <= 1'b1;
            if (s_first) begin
                pred_first <= pred_px;
                have_first <= 1'b1;
            end
            if (s_err) hist_err <= {hist_err[132:0], err7};
            if (s_land) begin
                nn_land   <= 1'b1;
                nn_land_x <= bx;
                have_first <= 1'b0;
                // every 10 balls -> one bar of the hit-rate graph
                if (s_blk) begin
                    hist_hits <= {hist_hits[35:0], q_hits};
                    blk_hits  <= 0;
                    blk_balls <= 0;
                end else begin
                    blk_hits  <= q_hits;
                    blk_balls <= blk_balls + 1'b1;
                end
            end
        end
    end

    // wall-bounce beep (the pause beep is raised in the button logic above)
    reg snd_bounce = 0;
    always @(posedge pclk) snd_bounce <= frame_tick && !demo && q_active && !q_over && !q_lost && q_wall;

    // ---------------- Sound: square-wave beeps at 48 kHz ----------------
    // half = samples per half wave: 48000 / (2 * half) Hz
    wire        audio_tick;
    reg  [15:0] snd_len   = 0;     // samples left to play
    reg  [8:0]  snd_half  = 0;
    reg  [8:0]  snd_ph    = 0;
    reg         snd_level = 0;
    reg         snd_sweep = 0;     // falling tone
    reg  [11:0] sweep_cnt = 0;

    always @(posedge pclk) begin
        if (snd_lost) begin
            snd_len <= 48000; snd_half <= 60; snd_sweep <= 1;   // 400 Hz falling, 1 s
            snd_ph <= 0; sweep_cnt <= 0;
        end else if (snd_paddle) begin
            snd_len <= 3600;  snd_half <= 27; snd_sweep <= 0;   // ~890 Hz, 75 ms
            snd_ph <= 0;
        end else if (snd_wall || snd_bounce) begin
            snd_len <= 2400;  snd_half <= 55; snd_sweep <= 0;   // ~440 Hz, 50 ms
            snd_ph <= 0;
        end else if (audio_tick && snd_len != 0) begin
            snd_len <= snd_len - 1'b1;
            if (snd_ph >= snd_half - 1) begin
                snd_ph    <= 0;
                snd_level <= ~snd_level;
            end else begin
                snd_ph <= snd_ph + 1'b1;
            end
            if (snd_sweep) begin
                if (sweep_cnt == 2399) begin      // every 50 ms, a bit lower
                    sweep_cnt <= 0;
                    snd_half  <= snd_half + 9'd6;
                end else begin
                    sweep_cnt <= sweep_cnt + 1'b1;
                end
            end
        end
    end

    localparam signed [15:0] VOL = 16'sd6000;     // out of 32767
    wire [15:0] audio = (snd_len == 0) ? 16'd0 : (snd_level ? VOL : -VOL);

    // ---------------- Font: 5x7 pixels per character ----------------
    // Character codes: 0-9 digits, then letters, 31 = space (O is drawn as 0)
    localparam [4:0] C_A = 10, C_D = 11, C_E = 12, C_G = 13, C_M = 14,
                     C_P = 15, C_R = 16, C_S = 17, C_U = 18, C_V = 19,
                     C_H = 20, C_I = 21, C_L = 22, C_N = 23, C_T = 24,
                     C_K = 25, C_W = 26, C_SP = 31;

    // 7 rows of 5 pixels, top row first, leftmost pixel = highest bit
    function [34:0] glyph(input [4:0] ch);
        case (ch)
            5'd0:  glyph = 35'b01110_10001_10001_10001_10001_10001_01110;
            5'd1:  glyph = 35'b00100_01100_00100_00100_00100_00100_01110;
            5'd2:  glyph = 35'b01110_10001_00001_00010_00100_01000_11111;
            5'd3:  glyph = 35'b11111_00010_00100_00010_00001_10001_01110;
            5'd4:  glyph = 35'b00010_00110_01010_10010_11111_00010_00010;
            5'd5:  glyph = 35'b11111_10000_11110_00001_00001_10001_01110;
            5'd6:  glyph = 35'b00110_01000_10000_11110_10001_10001_01110;
            5'd7:  glyph = 35'b11111_00001_00010_00100_01000_01000_01000;
            5'd8:  glyph = 35'b01110_10001_10001_01110_10001_10001_01110;
            5'd9:  glyph = 35'b01110_10001_10001_01111_00001_00010_01100;
            C_A:   glyph = 35'b01110_10001_10001_11111_10001_10001_10001;
            C_D:   glyph = 35'b11110_10001_10001_10001_10001_10001_11110;
            C_E:   glyph = 35'b11111_10000_10000_11110_10000_10000_11111;
            C_G:   glyph = 35'b01110_10001_10000_10111_10001_10001_01111;
            C_M:   glyph = 35'b10001_11011_10101_10101_10001_10001_10001;
            C_P:   glyph = 35'b11110_10001_10001_11110_10000_10000_10000;
            C_R:   glyph = 35'b11110_10001_10001_11110_10100_10010_10001;
            C_S:   glyph = 35'b01111_10000_10000_01110_00001_00001_11110;
            C_U:   glyph = 35'b10001_10001_10001_10001_10001_10001_01110;
            C_V:   glyph = 35'b10001_10001_10001_10001_10001_01010_00100;
            C_H:   glyph = 35'b10001_10001_10001_11111_10001_10001_10001;
            C_I:   glyph = 35'b01110_00100_00100_00100_00100_00100_01110;
            C_L:   glyph = 35'b10000_10000_10000_10000_10000_10000_11111;
            C_N:   glyph = 35'b10001_11001_10101_10011_10001_10001_10001;
            C_T:   glyph = 35'b11111_00100_00100_00100_00100_00100_00100;
            C_K:   glyph = 35'b10001_10010_10100_11000_10100_10010_10001;
            C_W:   glyph = 35'b10001_10001_10001_10101_10101_10101_01010;
            default: glyph = 35'd0;
        endcase
    endfunction

    // One row of a character (5 pixels, leftmost = highest bit); row 0..7
    function [4:0] font_row(input [4:0] ch, input [2:0] row);
        reg [34:0] gl;
        begin
            gl = glyph(ch);
            case (row)
                3'd0: font_row = gl[34:30];  3'd1: font_row = gl[29:25];  3'd2: font_row = gl[24:20];
                3'd3: font_row = gl[19:15];  3'd4: font_row = gl[14:10];  3'd5: font_row = gl[9:5];
                3'd6: font_row = gl[4:0];    default: font_row = 5'd0;
            endcase
        end
    endfunction

    // One pixel of that row; col 0..7
    function font_px(input [4:0] rb, input [2:0] col);
        case (col)
            3'd0: font_px = rb[4];  3'd1: font_px = rb[3];  3'd2: font_px = rb[2];
            3'd3: font_px = rb[1];  3'd4: font_px = rb[0];  default: font_px = 1'b0;
        endcase
    endfunction

    // ---- small text (4x size, 32 px per character, 40 characters per line) ----
    // line 0 (y 112): labels under the graphs;  line 1 (y 152): status
    function [4:0] small_ch(input line, input [5:0] c, input lp, input [19:0] st);
        if (!line)
            case (c)
                10: small_ch = C_H; 11: small_ch = C_I; 12: small_ch = C_T;
                14: small_ch = C_R; 15: small_ch = C_A; 16: small_ch = C_T; 17: small_ch = C_E;
                23: small_ch = C_E; 24: small_ch = C_R; 25: small_ch = C_R; 26: small_ch = 5'd0; 27: small_ch = C_R;
                31: small_ch = C_W; 32: small_ch = C_E; 33: small_ch = C_I; 34: small_ch = C_G;
                35: small_ch = C_H; 36: small_ch = C_T; 37: small_ch = C_S;
                default: small_ch = C_SP;
            endcase
        else
            case (c)
                7:  small_ch = C_A; 8: small_ch = C_I;
                10: small_ch = lp ? C_P : C_L;
                11: small_ch = lp ? C_A : C_E;
                12: small_ch = lp ? C_U : C_A;
                13: small_ch = lp ? C_S : C_R;
                14: small_ch = lp ? C_E : C_N;
                15: small_ch = lp ? C_D : C_I;
                16: small_ch = lp ? C_SP : C_N;
                17: small_ch = lp ? C_SP : C_G;
                20: small_ch = C_S; 21: small_ch = C_T; 22: small_ch = C_E; 23: small_ch = C_P; 24: small_ch = C_S;
                26: small_ch = {1'b0, st[19:16]}; 27: small_ch = {1'b0, st[15:12]};
                28: small_ch = {1'b0, st[11:8]};  29: small_ch = {1'b0, st[7:4]};
                30: small_ch = {1'b0, st[3:0]};   31: small_ch = C_K;
                default: small_ch = C_SP;
            endcase
    endfunction

    // ================= Drawing pipeline =================
    // stage 1: which objects cover this pixel; which character and font pixel
    // stage 2: look up the font row, graph values and weights
    // stage 3: pick the pixel from the row, weight colour
    // stage 4: pick the colour
    wire signed [12:0] x = {2'b00, hx};
    wire signed [12:0] y = {3'b000, vy};

    localparam SX = 36, SY = 30;                 // score position
    localparam MY = 320;                         // message row
    localparam GAX = 288, GBX = 656, HMX = 1008; // hit-rate graph, error graph, heat map
    localparam GY  = 16;                         // graphs: y 16..95
    localparam TY0 = 112, TY1 = 152;             // small text lines

    wire        show_over  = (state == OVER) && !demo;
    wire        show_pause = paused && !show_over && !demo;
    wire [12:0] mx0  = show_over ? 13'd352 : 13'd448;     // centred: (1280 - 64 * length) / 2
    wire [12:0] mw   = show_over ? 13'd576 : 13'd384;
    wire [12:0] sxo  = x - SX,  syo = y - SY;
    wire [12:0] mxo  = x - mx0, myo = y - MY;
    wire [3:0]  mi   = mxo[9:6];                 // character index in the message
    wire [12:0] gax  = x - GAX, gbx = x - GBX, hmx = x - HMX, gy = y - GY;

    reg [4:0] m_ch;
    always @(*) begin
        if (show_over)
            case (mi)
                0: m_ch = C_G; 1: m_ch = C_A; 2: m_ch = C_M; 3: m_ch = C_E; 4: m_ch = C_SP;
                5: m_ch = 5'd0; 6: m_ch = C_V; 7: m_ch = C_E; 8: m_ch = C_R;
                default: m_ch = C_SP;
            endcase
        else
            case (mi)
                0: m_ch = C_P; 1: m_ch = C_A; 2: m_ch = C_U; 3: m_ch = C_S; 4: m_ch = C_E;
                5: m_ch = C_D;
                default: m_ch = C_SP;
            endcase
    end

    wire in_t0 = (y >= TY0) && (y < TY0 + 28);
    wire in_t1 = (y >= TY1) && (y < TY1 + 28);
    wire [12:0] tyo = in_t0 ? y - TY0 : y - TY1;
    wire pm_show = demo && (state == PLAY) && pred_desc && (dy > 0);

    // text characters are looked up one column ahead (chars change every 32 px)
    reg       t_ln_r = 0;
    reg [5:0] t_col_r = 0;
    reg [4:0] t_nxt = 0, t_fix = 0;
    reg       t_dig = 0;
    reg [2:0] t_dsel = 0;
    always @(posedge pclk) begin
        t_ln_r  <= in_t1;
        t_col_r <= hx[10:5] + 6'd1;
        t_fix   <= small_ch(t_ln_r, t_col_r, learn_paused, 20'd0);
        t_dig   <= t_ln_r && (t_col_r >= 26) && (t_col_r <= 30);
        t_dsel  <= t_col_r[2:0] - 3'd2;          // 26 -> 0 ... 30 -> 4
        t_nxt   <= !t_dig ? t_fix :
                   (t_dsel == 0) ? {1'b0, steps_k[19:16]} : (t_dsel == 1) ? {1'b0, steps_k[15:12]} :
                   (t_dsel == 2) ? {1'b0, steps_k[11:8]}  : (t_dsel == 3) ? {1'b0, steps_k[7:4]} :
                                   {1'b0, steps_k[3:0]};
    end

    // ---- stage 1 ----
    reg       p1_vis = 0, p1_wall = 0, p1_ball = 0, p1_pad = 0, p1_life = 0, p1_red = 0;
    reg       p1_sbox = 0, p1_mbox = 0, p1_tbox = 0, p1_tline = 0, p1_mark = 0;
    reg [4:0] p1_sch = 0, p1_mch = 0, p1_tch = 0;
    reg [2:0] p1_scol = 0, p1_srow = 0, p1_mcol = 0, p1_mrow = 0, p1_tcol = 0, p1_trow = 0;
    reg       p1_ga = 0, p1_gb = 0, p1_gagap = 0, p1_gbgap = 0, p1_hm = 0, p1_hmgap = 0;
    reg [4:0] p1_gai = 0, p1_gbi = 0;
    reg [6:0] p1_gh = 0;                          // height above the graph's bottom, 0..79
    reg [5:0] p1_ha = 0;
    always @(posedge pclk) begin
        p1_vis  <= (hx < W) && (vy < H);
        p1_wall <= (y < WALL) || (x < XMIN) || (x >= XMAX);
        p1_ball <= (state == PLAY) && (x >= bx) && (x < bx + BALL) && (y >= by) && (y < by + BALL);
        p1_pad  <= (x >= px) && (x < px + PW) && (y >= PY) && (y < PY + PH);
        p1_life <= !demo && (y >= 36) && (y < 52) &&
                   (((balls >= 1) && (x >= 1236) && (x < 1252)) ||
                    ((balls >= 2) && (x >= 1208) && (x < 1224)) ||
                    ((balls >= 3) && (x >= 1180) && (x < 1196)));
        p1_red  <= (state == LOST) && frame[2];
        p1_sbox <= (x >= SX) && (x < SX + 192) && (y >= SY) && (y < SY + 56);
        p1_sch  <= (sxo[7:6] == 0) ? {1'b0, sc2} : (sxo[7:6] == 1) ? {1'b0, sc1} : {1'b0, sc0};
        p1_scol <= sxo[5:3];
        p1_srow <= syo[5:3];
        p1_mbox <= (show_over || show_pause) && (x >= mx0) && (mxo < mw) && (y >= MY) && (y < MY + 56);
        p1_mch  <= m_ch;
        p1_mcol <= mxo[5:3];
        p1_mrow <= myo[5:3];
        // demo extras
        p1_tbox  <= demo && (in_t0 || in_t1) && (hx < W);
        p1_tline <= in_t1;
        if (hx[4:0] == 5'd0) p1_tch <= t_nxt;
        p1_tcol  <= hx[4:2];
        p1_trow  <= tyo[4:2];
        p1_ga    <= demo && (x >= GAX) && (x < GAX + 320) && (y >= GY) && (y < GY + 80);
        p1_gb    <= demo && (x >= GBX) && (x < GBX + 320) && (y >= GY) && (y < GY + 80);
        p1_gai   <= gax[8:4];
        p1_gbi   <= gbx[8:4];
        p1_gagap <= gax[3:0] >= 13;
        p1_gbgap <= gbx[3:0] >= 13;
        p1_gh    <= 7'd79 - gy[6:0];
        p1_hm    <= demo && (x >= HMX) && (x < HMX + 192) && (y >= GY) && (y < GY + 80);
        p1_hmgap <= (hmx[3:0] >= 14) || (gy[3:0] >= 14);
        p1_ha    <= (gy[6:4] == 4) ? 6'd48 + hmx[7:4] : {hmx[7:4], gy[5:4]};
        p1_mark  <= pm_show && (y >= 702) && (y < 714) && (x >= pm_lo) && (x < pm_hi);
    end
    assign heat_addr = p1_ha;

    // graph values for the bar under this pixel (bar 19 = newest)
    wire [4:0] ga_k = 5'd19 - p1_gai;
    wire [4:0] gb_k = 5'd19 - p1_gbi;
    wire [3:0] ga_v = hist_hits[ga_k*4 +: 4];
    wire [6:0] gb_v = hist_err[gb_k*7 +: 7];

    // ---- stage 2 ----
    reg       p2_vis = 0, p2_wall = 0, p2_ball = 0, p2_pad = 0, p2_life = 0, p2_red = 0;
    reg [4:0] p2_srb = 0, p2_mrb = 0, p2_trb = 0;
    reg [2:0] p2_scol = 0, p2_mcol = 0, p2_tcol = 0;
    reg       p2_tline = 0, p2_mark = 0;
    reg       p2_gabg = 0, p2_gbbg = 0, p2_gabar = 0, p2_gbbar = 0, p2_hm = 0, p2_hmgap = 0;
    reg [3:0] p2_hv = 0;
    always @(posedge pclk) begin
        p2_vis  <= p1_vis;  p2_wall <= p1_wall; p2_ball <= p1_ball;
        p2_pad  <= p1_pad;  p2_life <= p1_life; p2_red  <= p1_red;
        p2_srb  <= p1_sbox ? font_row(p1_sch, p1_srow) : 5'd0;
        p2_mrb  <= p1_mbox ? font_row(p1_mch, p1_mrow) : 5'd0;
        p2_trb  <= p1_tbox ? font_row(p1_tch, p1_trow) : 5'd0;
        p2_scol <= p1_scol;
        p2_mcol <= p1_mcol;
        p2_tcol <= p1_tcol;
        p2_tline <= p1_tline;
        p2_mark <= p1_mark;
        p2_gabg  <= p1_ga;
        p2_gbbg  <= p1_gb;
        p2_gabar <= p1_ga && !p1_gagap && (p1_gh < {ga_v, 3'b000});
        p2_gbbar <= p1_gb && !p1_gbgap && (p1_gh < gb_v);
        p2_hm    <= p1_hm;
        p2_hmgap <= p1_hmgap;
        p2_hv    <= heat_val;
    end

    // ---- stage 3 ----
    reg p3_vis = 0, p3_wall = 0, p3_ball = 0, p3_pad = 0, p3_life = 0, p3_red = 0;
    reg p3_score = 0, p3_msg = 0, p3_text = 0, p3_tline = 0, p3_mark = 0;
    reg p3_gabg = 0, p3_gbbg = 0, p3_gabar = 0, p3_gbbar = 0, p3_hm = 0, p3_hmcell = 0;
    reg [7:0] p3_hr = 0, p3_hg = 0, p3_hb = 0;
    always @(posedge pclk) begin
        p3_vis   <= p2_vis;  p3_wall <= p2_wall; p3_ball <= p2_ball;
        p3_pad   <= p2_pad;  p3_life <= p2_life; p3_red  <= p2_red;
        p3_score <= font_px(p2_srb, p2_scol);
        p3_msg   <= font_px(p2_mrb, p2_mcol);
        p3_text  <= font_px(p2_trb, p2_tcol);
        p3_tline <= p2_tline;
        p3_mark  <= p2_mark;
        p3_gabg  <= p2_gabg;  p3_gbbg <= p2_gbbg;
        p3_gabar <= p2_gabar; p3_gbbar <= p2_gbbar;
        p3_hm    <= p2_hm;
        p3_hmcell <= p2_hm && !p2_hmgap;
        // weight colour: orange for positive, blue for negative, brighter = bigger
        p3_hr <= p2_hv[3] ? 8'd20 : 8'd40 + {p2_hv[2:0], 5'b0};
        p3_hg <= 8'd20 + {p2_hv[2:0], 4'b0};
        p3_hb <= p2_hv[3] ? 8'd40 + {p2_hv[2:0], 5'b0} : 8'd20;
    end

    // ---- stage 4: colour ----
    reg [7:0] r = 0, g = 0, b = 0;
    always @(posedge pclk) begin
        if (!p3_vis)        begin r <= 8'd0;   g <= 8'd0;   b <= 8'd0;   end
        else if (p3_msg)    begin r <= 8'd255; g <= 8'd220; b <= 8'd0;   end
        else if (p3_ball)   begin r <= 8'd255; g <= 8'd255; b <= 8'd255; end
        else if (p3_pad)    begin r <= 8'd255; g <= 8'd200; b <= 8'd0;   end
        else if (p3_mark)   begin r <= 8'd0;   g <= 8'd230; b <= 8'd255; end
        else if (p3_wall)   begin r <= 8'd120; g <= 8'd120; b <= 8'd140; end
        else if (p3_score)  begin r <= 8'd170; g <= 8'd200; b <= 8'd255; end
        else if (p3_life)   begin r <= 8'd255; g <= 8'd255; b <= 8'd255; end
        else if (p3_text)   begin
            if (p3_tline && learn_paused) begin r <= 8'd255; g <= 8'd200; b <= 8'd0; end
            else                          begin r <= 8'd200; g <= 8'd210; b <= 8'd230; end
        end
        else if (p3_gabar)  begin r <= 8'd70;  g <= 8'd220; b <= 8'd100; end
        else if (p3_gbbar)  begin r <= 8'd240; g <= 8'd90;  b <= 8'd70;  end
        else if (p3_hmcell) begin r <= p3_hr;  g <= p3_hg;  b <= p3_hb;  end
        else if (p3_gabg || p3_gbbg || p3_hm)
                            begin r <= 8'd25;  g <= 8'd25;  b <= 8'd70;  end
        else if (p3_red)    begin r <= 8'd120; g <= 8'd0;   b <= 8'd0;   end
        else                begin r <= 8'd0;   g <= 8'd0;   b <= 8'd50;  end
    end

    // The colour is 4 clocks behind (hx, vy); hdmi_out wants the position
    // whose colour arrives one clock later, so give it (hx, vy) delayed by 3.
    reg [10:0] hx1 = 0, hx2 = 0, hx3 = 0;
    reg [9:0]  vy1 = 0, vy2 = 0, vy3 = 0;
    always @(posedge pclk) begin
        hx1 <= hx; hx2 <= hx1; hx3 <= hx2;
        vy1 <= vy; vy2 <= vy1; vy3 <= vy2;
    end

    hdmi_out hdmi (
        .clk27(clk), .pclk(pclk), .locked(locked),
        .hx(hx3), .vy(vy3), .r(r), .g(g), .b(b),
        .audio_in(audio), .audio_tick(audio_tick),
        .tmds_clk_p(tmds_clk_p), .tmds_clk_n(tmds_clk_n),
        .tmds_d_p({tmds_d2_p, tmds_d1_p, tmds_d0_p}),
        .tmds_d_n({tmds_d2_n, tmds_d1_n, tmds_d0_n})
    );

    // ---------------- LEDs ----------------
    wire blink = frame[2];                       // ~7.5 Hz
    wire [3:0] last_rate = hist_hits[3:0];       // hits out of the last 10 balls
    wire [5:0] rate_bar = (last_rate >= 10) ? 6'b111111 : (last_rate >= 8) ? 6'b011111 :
                          (last_rate >= 7)  ? 6'b001111 : (last_rate >= 5) ? 6'b000111 :
                          (last_rate >= 3)  ? 6'b000011 : (last_rate >= 1) ? 6'b000001 : 6'b000000;
    wire [5:0] led_on = demo ? rate_bar :
                        (state == LOST) ? {6{blink}} :
                        {s2_down & blink, 4'b0000, s1_down & blink};
    assign led = ~led_on;
endmodule
