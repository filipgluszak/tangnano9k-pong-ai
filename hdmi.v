// HDMI output with audio for the Tang Nano 9K - 1280x720 @ 60 Hz (720p)
//
// Video: CEA VIC 4, 74.25 MHz pixel clock, 742.5 Mbit/s per channel.
//        27 MHz crystal * 55 / 4 = 371.25 MHz serializer clock (both edges),
//        / 5 = 74.25 MHz pixel clock.
// Audio: 48 kHz, 16-bit, the same sound on left and right.
//
// Besides pixels, HDMI sends small 32-clock packets in the blanking gap
// of each line ("data islands"): audio samples, audio clock regeneration,
// AVI InfoFrame and Audio InfoFrame.
// Layout of one line (pixel clocks, 1650 per line):
//      0..1279  video             1284..1291  island preamble
//   1292..1293  guard band        1294..1357  two packets (32 clocks each)
//   1358..1359  guard band        1390..1429  hsync
//   1640..1647  video preamble    1648..1649  video guard band
//
// Packet details follow the HDMI 1.x spec as implemented by the
// open-source hdl-util/hdmi project.

// ---------------- 1280x720 timing counters ----------------
module video_timing (
    input  wire        pclk,
    output reg  [10:0] hx = 0,      // 0..1649
    output reg  [9:0]  vy = 0       // 0..749
);
    always @(posedge pclk) begin
        if (hx == 1649) begin
            hx <= 0;
            vy <= (vy == 749) ? 10'd0 : vy + 1'b1;
        end else begin
            hx <= hx + 1'b1;
        end
    end
endmodule

// ---------------- One TMDS channel (3 pipeline stages) ----------------
// mode 0: control (2 bits)   mode 1: video (8b/10b)
// mode 2: TERC4 (4 bits)     mode 3: fixed 10-bit word (guard band)
module tmds_channel (
    input  wire       clk,
    input  wire [1:0] mode,
    input  wire [7:0] d,
    input  wire [1:0] c,
    input  wire [3:0] nib,
    input  wire [9:0] fixed,
    output reg  [9:0] q = 0
);
    function [3:0] ones8(input [7:0] v);
        ones8 = v[0]+v[1]+v[2]+v[3]+v[4]+v[5]+v[6]+v[7];
    endfunction

    function [9:0] terc4(input [3:0] x);
        case (x)
            4'h0: terc4 = 10'b1010011100;  4'h1: terc4 = 10'b1001100011;
            4'h2: terc4 = 10'b1011100100;  4'h3: terc4 = 10'b1011100010;
            4'h4: terc4 = 10'b0101110001;  4'h5: terc4 = 10'b0100011110;
            4'h6: terc4 = 10'b0110001110;  4'h7: terc4 = 10'b0100111100;
            4'h8: terc4 = 10'b1011001100;  4'h9: terc4 = 10'b0100111001;
            4'hA: terc4 = 10'b0110011100;  4'hB: terc4 = 10'b1011000110;
            4'hC: terc4 = 10'b1010001110;  4'hD: terc4 = 10'b1001110001;
            4'hE: terc4 = 10'b0101100011;  4'hF: terc4 = 10'b1011000011;
        endcase
    endfunction

    // ---- stage A: transition-minimised word, and everything else ready-made ----
    wire [3:0] n1d = ones8(d);
    wire use_xnor = (n1d > 4) || (n1d == 4 && d[0] == 1'b0);
    wire [8:0] qm;
    assign qm[0] = d[0];
    genvar i;
    generate
        for (i = 1; i < 8; i = i + 1) begin : g
            assign qm[i] = use_xnor ? ~(qm[i-1] ^ d[i]) : (qm[i-1] ^ d[i]);
        end
    endgenerate
    assign qm[8] = ~use_xnor;

    reg [1:0] mode_a = 0;
    reg [8:0] qm_a = 0;
    reg [9:0] other_a = 0;         // control / TERC4 / fixed word
    always @(posedge clk) begin
        mode_a <= mode;
        qm_a   <= qm;
        case (mode)
            2'd0: case (c)
                      2'b00: other_a <= 10'b1101010100;
                      2'b01: other_a <= 10'b0010101011;
                      2'b10: other_a <= 10'b0101010100;
                      2'b11: other_a <= 10'b1010101011;
                  endcase
            2'd2: other_a <= terc4(nib);
            default: other_a <= fixed;
        endcase
    end

    // ---- stage B: count the 1 bits ----
    reg [1:0] mode_b = 0;
    reg [8:0] qm_b = 0;
    reg [9:0] other_b = 0;
    reg signed [4:0] diff = 0;                               // (#1 - #0) / 2
    always @(posedge clk) begin
        mode_b  <= mode_a;
        qm_b    <= qm_a;
        other_b <= other_a;
        diff    <= $signed({1'b0, ones8(qm_a[7:0])}) - 5'sd4;
    end

    // ---- stage C: keep the line DC balanced ----
    reg signed [4:0] cnt = 0;                                // running disparity / 2
    always @(posedge clk) begin
        if (mode_b != 2'd1) begin
            cnt <= 0;
            q   <= other_b;
        end else if (cnt == 0 || diff == 0) begin
            q   <= {~qm_b[8], qm_b[8], qm_b[8] ? qm_b[7:0] : ~qm_b[7:0]};
            cnt <= qm_b[8] ? cnt + diff : cnt - diff;
        end else if ((cnt > 0 && diff > 0) || (cnt < 0 && diff < 0)) begin
            q   <= {1'b1, qm_b[8], ~qm_b[7:0]};
            cnt <= cnt + qm_b[8] - diff;
        end else begin
            q   <= {1'b0, qm_b[8], qm_b[7:0]};
            cnt <= cnt - !qm_b[8] + diff;
        end
    end
endmodule

// ---------------- HDMI transmitter ----------------
module hdmi_out (
    input  wire        clk27,
    output wire        pclk,          // 74.25 MHz pixel clock for the design
    output wire        locked,
    input  wire [10:0] hx,            // position whose colour arrives next clock
    input  wire [9:0]  vy,
    input  wire [7:0]  r, g, b,       // colour for (hx, vy), one clock later
    input  wire [15:0] audio_in,      // signed sample, read on audio_tick
    output reg         audio_tick = 0,// 48 kHz pulse
    output wire        tmds_clk_p, tmds_clk_n,
    output wire [2:0]  tmds_d_p, tmds_d_n
);
    // ---------------- clocks ----------------
    wire clk371;
    rPLL #(
        .FCLKIN("27.0"), .IDIV_SEL(3), .FBDIV_SEL(54), .ODIV_SEL(2)
    ) pll (
        .CLKIN(clk27), .CLKOUT(clk371), .LOCK(locked),
        .CLKOUTP(), .CLKOUTD(), .CLKOUTD3(),
        .RESET(1'b0), .RESET_P(1'b0), .CLKFB(1'b0),
        .FBDSEL(6'b0), .IDSEL(6'b0), .ODSEL(6'b0),
        .PSDA(4'b0), .DUTYDA(4'b0), .FDLY(4'b0)
    );
    CLKDIV #(.DIV_MODE("5"), .GSREN("false")) div5 (
        .HCLKIN(clk371), .RESETN(locked), .CALIB(1'b0), .CLKOUT(pclk)
    );

    // ---------------- 48 kHz audio clock ----------------
    // 74.25 MHz / 48 kHz = 1546.875 = 12375 / 8: add 8 per clock, wrap at 12375
    reg [13:0] aacc = 0;
    always @(posedge pclk) begin
        if (aacc >= 12375 - 8) begin
            aacc       <= aacc + 8 - 12375;
            audio_tick <= 1'b1;
        end else begin
            aacc       <= aacc + 8;
            audio_tick <= 1'b0;
        end
    end

    // Collect samples between islands (about 1.07 per line, never more than 3)
    reg [15:0] fs0 = 0, fs1 = 0, fs2 = 0;
    reg [1:0]  fn  = 0;
    reg [15:0] ps0 = 0, ps1 = 0, ps2 = 0;     // samples for this line's packet
    reg [1:0]  pn  = 0;
    reg [1:0]  psel = 0;                      // which packet goes in slot 2
    reg [7:0]  frame_idx = 0;                 // IEC 60958 frame number 0..191

    wire latch = (hx == 1280);                // take the samples
    wire build = (hx == 1281);                // packet bytes -> registers
    wire load  = (hx == 1282);                // + error correction -> shift registers

    always @(posedge pclk) begin
        if (latch) begin
            ps0 <= fs0; ps1 <= fs1; ps2 <= fs2; pn <= fn;
            // slot 2: AVI InfoFrame and Audio InfoFrame once per frame,
            // clock regeneration every 4th line, otherwise empty
            psel <= (vy == 0) ? 2'd1 : (vy == 1) ? 2'd2 : (vy[1:0] == 2'd2) ? 2'd3 : 2'd0;
            if (audio_tick) begin fs0 <= audio_in; fn <= 1; end
            else fn <= 0;
        end else if (audio_tick && fn != 3) begin
            case (fn)
                2'd0: fs0 <= audio_in;
                2'd1: fs1 <= audio_in;
                default: fs2 <= audio_in;
            endcase
            fn <= fn + 1'b1;
        end
    end

    // ---------------- packet building ----------------
    // BCH error-correction code, bits fed LSB first, polynomial 0x83
    function [7:0] ecc24(input [23:0] v);
        integer k; reg [7:0] e;
        begin
            e = 0;
            for (k = 0; k < 24; k = k + 1) e = (e >> 1) ^ ((e[0] ^ v[k]) ? 8'h83 : 8'h00);
            ecc24 = e;
        end
    endfunction
    function [7:0] ecc56(input [55:0] v);
        integer k; reg [7:0] e;
        begin
            e = 0;
            for (k = 0; k < 56; k = k + 1) e = (e >> 1) ^ ((e[0] ^ v[k]) ? 8'h83 : 8'h00);
            ecc56 = e;
        end
    endfunction

    // frame number of sample i in this packet
    function [7:0] fidx(input [7:0] base, input [1:0] i);
        reg [8:0] t;
        begin
            t = base + i;
            fidx = (t >= 192) ? t - 192 : t;
        end
    endfunction

    // One audio subpacket: 24-bit left + right (16-bit sample in the top
    // bits), then V/U/C/P bits. Channel status says "PCM, 48 kHz, 16 bit".
    function [55:0] asub(input [15:0] s, input [7:0] idx);
        reg c, p;
        begin
            c = (idx == 25) || (idx == 33);
            p = ^{s, c};
            asub = {p, c, 2'b00, p, c, 2'b00, s[15:8], s[7:0], 8'h00, s[15:8], s[7:0], 8'h00};
        end
    endfunction

    wire [7:0] i0 = fidx(frame_idx, 0);
    wire [7:0] i1 = fidx(frame_idx, 1);
    wire [7:0] i2 = fidx(frame_idx, 2);
    wire [2:0] present = (pn == 0) ? 3'b000 : (pn == 1) ? 3'b001 : (pn == 2) ? 3'b011 : 3'b111;
    wire [2:0] bflag   = present & {i2 == 0, i1 == 0, i0 == 0};

    // Slot 2 packets
    //   AVI InfoFrame: RGB full range, 16:9, VIC 4 (720p60).
    //   Audio InfoFrame: 2 channels, rest "refer to stream".
    //   Audio clock regeneration: N = 6144, CTS = 74250 (48 kHz @ 74.25 MHz)
    localparam [23:0] HDR_AVI = {8'h0D, 8'h02, 8'h82};
    localparam [55:0] AVI0    = {8'h00, 8'h00, 8'h04, 8'h08, 8'h28, 8'h00, 8'h3B};
    localparam [23:0] HDR_AIF = {8'h0A, 8'h01, 8'h84};
    localparam [55:0] AIF0    = {8'h00, 8'h00, 8'h00, 8'h00, 8'h00, 8'h01, 8'h70};
    localparam [23:0] HDR_ACR = {8'h00, 8'h00, 8'h01};
    localparam [55:0] ACR     = {8'h00, 8'h18, 8'h00, 8'h0A, 8'h22, 8'h01, 8'h00};

    // Packet bytes, registered (step "build")
    reg [23:0] hdr_a = 0, hdr_b = 0;
    reg [55:0] sub_a0 = 0, sub_a1 = 0, sub_a2 = 0, sub_b0 = 0, sub_b123 = 0;
    always @(posedge pclk) if (build) begin
        // slot 1: audio samples, or a null packet if there are none
        hdr_a  <= (pn == 0) ? 24'd0 : {1'b0, bflag, 4'b0000, 5'b00000, present, 8'h02};
        sub_a0 <= present[0] ? asub(ps0, i0) : 56'd0;
        sub_a1 <= present[1] ? asub(ps1, i1) : 56'd0;
        sub_a2 <= present[2] ? asub(ps2, i2) : 56'd0;
        case (psel)
            2'd1:    begin hdr_b <= HDR_AVI; sub_b0 <= AVI0;  sub_b123 <= 56'd0; end
            2'd2:    begin hdr_b <= HDR_AIF; sub_b0 <= AIF0;  sub_b123 <= 56'd0; end
            2'd3:    begin hdr_b <= HDR_ACR; sub_b0 <= ACR;   sub_b123 <= ACR;   end
            default: begin hdr_b <= 24'd0;   sub_b0 <= 56'd0; sub_b123 <= 56'd0; end
        endcase
    end

    // Shift registers holding both packets (slot 1 in the low bits)
    reg [63:0]  sr_h  = 0;
    reg [127:0] sr_s0 = 0, sr_s1 = 0, sr_s2 = 0, sr_s3 = 0;

    // ---------------- what each clock of the line carries ----------------
    wire vid    = (hx < 1280) && (vy < 720);
    wire vline  = (vy < 719) || (vy == 749);         // next line has video
    wire vpre   = vline && (hx >= 1640) && (hx < 1648);
    wire vguard = vline && (hx >= 1648);
    wire ipre   = (hx >= 1284) && (hx < 1292);
    wire iguard = (hx == 1292) || (hx == 1293) || (hx == 1358) || (hx == 1359);
    wire idata  = (hx >= 1294) && (hx < 1358);
    wire hs     = (hx >= 1390) && (hx < 1430);       // active high for 720p
    wire vs     = (vy >= 725) && (vy < 730);         // active high for 720p

    localparam [9:0] VGUARD_02 = 10'b1011001100;
    localparam [9:0] VGUARD_1  = 10'b0100110011;
    localparam [9:0] IGUARD_12 = 10'b0100110011;

    reg [1:0] m0 = 0, m1 = 0, m2 = 0;
    reg [1:0] c0 = 0, c1 = 0, c2 = 0;
    reg [3:0] n0 = 0, n1 = 0, n2 = 0;
    reg [9:0] f0 = 0, f1 = 0, f2 = 0;

    always @(posedge pclk) begin
        if (load) begin
            sr_h  <= {ecc24(hdr_b),     hdr_b,     ecc24(hdr_a),  hdr_a};
            sr_s0 <= {ecc56(sub_b0),    sub_b0,    ecc56(sub_a0), sub_a0};
            sr_s1 <= {ecc56(sub_b123),  sub_b123,  ecc56(sub_a1), sub_a1};
            sr_s2 <= {ecc56(sub_b123),  sub_b123,  ecc56(sub_a2), sub_a2};
            sr_s3 <= {ecc56(sub_b123),  sub_b123,  8'h00,         56'd0};
            frame_idx <= fidx(frame_idx, pn);
        end else if (idata) begin
            sr_h  <= sr_h  >> 1;
            sr_s0 <= sr_s0 >> 2;
            sr_s1 <= sr_s1 >> 2;
            sr_s2 <= sr_s2 >> 2;
            sr_s3 <= sr_s3 >> 2;
        end

        // defaults: control period
        m0 <= 0; c0 <= {vs, hs};
        m1 <= 0; c1 <= 2'b00;
        m2 <= 0; c2 <= 2'b00;

        if (vid) begin
            m0 <= 1; m1 <= 1; m2 <= 1;
        end else if (vguard) begin
            m0 <= 3; f0 <= VGUARD_02;
            m1 <= 3; f1 <= VGUARD_1;
            m2 <= 3; f2 <= VGUARD_02;
        end else if (vpre) begin
            c1 <= 2'b01;
        end else if (ipre) begin
            c1 <= 2'b01; c2 <= 2'b01;
        end else if (iguard) begin
            m0 <= 2; n0 <= {2'b11, vs, hs};
            m1 <= 3; f1 <= IGUARD_12;
            m2 <= 3; f2 <= IGUARD_12;
        end else if (idata) begin
            m0 <= 2; n0 <= {1'b1, sr_h[0], vs, hs};
            m1 <= 2; n1 <= {sr_s3[0], sr_s2[0], sr_s1[0], sr_s0[0]};
            m2 <= 2; n2 <= {sr_s3[1], sr_s2[1], sr_s1[1], sr_s0[1]};
        end
    end

    // ---------------- encode, serialize, output ----------------
    wire [9:0] q0, q1, q2;
    tmds_channel ch0 (.clk(pclk), .mode(m0), .d(b), .c(c0), .nib(n0), .fixed(f0), .q(q0));
    tmds_channel ch1 (.clk(pclk), .mode(m1), .d(g), .c(c1), .nib(n1), .fixed(f1), .q(q1));
    tmds_channel ch2 (.clk(pclk), .mode(m2), .d(r), .c(c2), .nib(n2), .fixed(f2), .q(q2));

    wire [9:0] words [0:3];
    assign words[0] = q0;
    assign words[1] = q1;
    assign words[2] = q2;
    assign words[3] = 10'b0000011111;   // TMDS clock: one pixel-clock period

    wire [3:0] ser;
    genvar k;
    generate
        for (k = 0; k < 4; k = k + 1) begin : s
            OSER10 #(.GSREN("false"), .LSREN("true")) oser (
                .D0(words[k][0]), .D1(words[k][1]), .D2(words[k][2]),
                .D3(words[k][3]), .D4(words[k][4]), .D5(words[k][5]),
                .D6(words[k][6]), .D7(words[k][7]), .D8(words[k][8]),
                .D9(words[k][9]),
                .PCLK(pclk), .FCLK(clk371), .RESET(~locked), .Q(ser[k])
            );
        end
    endgenerate

    ELVDS_OBUF obuf0 (.I(ser[0]), .O(tmds_d_p[0]), .OB(tmds_d_n[0]));
    ELVDS_OBUF obuf1 (.I(ser[1]), .O(tmds_d_p[1]), .OB(tmds_d_n[1]));
    ELVDS_OBUF obuf2 (.I(ser[2]), .O(tmds_d_p[2]), .OB(tmds_d_n[2]));
    ELVDS_OBUF obufc (.I(ser[3]), .O(tmds_clk_p),  .OB(tmds_clk_n));
endmodule
