// HW-01 testbench for gj_mfma2_pipe: random + boundary vectors against a
// 128-bit Verilog oracle, checks latency/throughput order.
`timescale 1ns/1ps
module gj_mfma2_pipe_tb;
    localparam integer N = 4000;
    reg clk = 0, rst_n = 0, flush = 0, in_valid = 0;
    reg [63:0] a = 0, b = 0, acc = 0;
    reg cin = 0;
    wire in_ready, out_valid, cf;
    wire [63:0] lo, hi;

    gj_mfma2_pipe dut (
        .clk(clk), .rst_n(rst_n), .flush(flush), .in_valid(in_valid),
        .a(a), .b(b), .acc(acc), .cin(cin),
        .in_ready(in_ready), .out_valid(out_valid), .lo(lo), .hi(hi), .cf(cf)
    );

    always #5 clk = ~clk;
    integer cyc = 0;
    always @(posedge clk) cyc <= cyc + 1;

    reg [63:0] exp_lo [0:N-1];
    reg [63:0] exp_hi [0:N-1];
    reg        exp_cf [0:N-1];
    integer i, fails = 0, checks = 0, out_idx = 0;
    integer seed = 32'h13572468;
    integer first_in_cyc = -1, last_out_cyc = -1;
    reg [127:0] p;
    reg [64:0] ls;
    reg [63:0] hs;

    task checkOut;
        begin
            checks = checks + 1;
            if (out_idx >= N) begin
                fails = fails + 1;
                $display("UNEXPECTED OUTPUT at cyc=%0d", cyc);
            end else if (lo !== exp_lo[out_idx] || hi !== exp_hi[out_idx] || cf !== exp_cf[out_idx]) begin
                fails = fails + 1;
                if (fails <= 8)
                    $display("MISMATCH idx=%0d got lo=%h hi=%h cf=%b want lo=%h hi=%h cf=%b",
                             out_idx, lo, hi, cf, exp_lo[out_idx], exp_hi[out_idx], exp_cf[out_idx]);
            end
            out_idx = out_idx + 1;
            last_out_cyc = cyc;
        end
    endtask

    initial begin
        #22 rst_n = 1;
        for (i = 0; i < N + 4; i = i + 1) begin
            @(negedge clk);
            if (i < N) begin
                if (i == 0) begin a = 64'hffffffffffffffff; b = 64'hffffffffffffffff; acc = 64'hffffffffffffffff; cin = 1'b1; end
                else if (i == 1) begin a = 0; b = 0; acc = 0; cin = 1'b1; end
                else if (i == 2) begin a = 1; b = 64'hffffffffffffffff; acc = 0; cin = 1'b0; end
                else if (i == 3) begin a = 64'hffffffffffffffff; b = 64'hffffffffffffffff; acc = 0; cin = 1'b0; end
                else if (i == 4) begin a = 64'h8000000000000000; b = 2; acc = 64'hffffffffffffffff; cin = 1'b1; end
                else if (i == 5) begin a = 32'hffffffff; b = 32'hffffffff; acc = 64'hffffffff; cin = 1'b1; end
                else begin
                    a = {$random(seed), $random(seed)};
                    b = {$random(seed), $random(seed)};
                    acc = {$random(seed), $random(seed)};
                    cin = $random(seed) & 1;
                end
                in_valid = 1'b1;
                if (i == 0) first_in_cyc = cyc + 1; // sampled at next posedge
                p = a * b;
                ls = {1'b0, p[63:0]} + {1'b0, acc} + {64'd0, cin};
                hs = p[127:64] + {63'd0, ls[64]};
                exp_lo[i] = ls[63:0];
                exp_hi[i] = hs;
                exp_cf[i] = (hs != 64'd0);
            end else begin
                in_valid = 1'b0;
            end
            @(posedge clk); #1;
            if (out_valid) checkOut();
        end
        if (out_idx != N) begin fails = fails + 1; $display("DRAIN FAIL out_idx=%0d want=%0d", out_idx, N); end
        $display("RTL_MFMA2_PIPE %s checks=%0d fails=%0d cycles=%0d (N=%0d, N+2 expected)",
                 fails == 0 ? "OK" : "FAIL", checks, fails,
                 last_out_cyc - first_in_cyc + 1, N);
        $finish;
    end
endmodule