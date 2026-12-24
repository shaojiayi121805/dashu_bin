// HW-01: 3-stage pipelined 64x64->128 multiply-accumulate RTL prototype.
// Implements the GJ-ISA MFMA2 primitive:
//   {hi, lo} = a*b + acc + cin ; cf = (hi != 0)
// Latency 3 cycles, throughput 1 operation/cycle, fully pipelined.
// Stage 1: register 4 x (32x32->64) partial products.
// Stage 2: reduce partial products to a 128-bit product.
// Stage 3: add accumulator + carry-in, register outputs.
`timescale 1ns/1ps
module gj_mfma2_pipe (
    input  wire        clk,
    input  wire        rst_n,
    input  wire        flush,
    input  wire        in_valid,
    input  wire [63:0] a,
    input  wire [63:0] b,
    input  wire [63:0] acc,
    input  wire        cin,
    output wire        in_ready,
    output wire        out_valid,
    output reg  [63:0] lo,
    output reg  [63:0] hi,
    output reg         cf
);
    assign in_ready = 1'b1;

    // ---------------- stage 1: partial products ----------------
    reg        v1;
    reg [63:0] pp0_s1, pp1_s1, pp2_s1, pp3_s1;
    reg [63:0] acc_s1;
    reg        cin_s1;

    wire [63:0] pp0_w = a[31:0]  * b[31:0];
    wire [63:0] pp1_w = a[31:0]  * b[63:32];
    wire [63:0] pp2_w = a[63:32] * b[31:0];
    wire [63:0] pp3_w = a[63:32] * b[63:32];

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            v1 <= 1'b0; pp0_s1 <= 64'd0; pp1_s1 <= 64'd0;
            pp2_s1 <= 64'd0; pp3_s1 <= 64'd0; acc_s1 <= 64'd0; cin_s1 <= 1'b0;
        end else if (flush) begin
            v1 <= 1'b0;
        end else begin
            v1 <= in_valid;
            if (in_valid) begin
                pp0_s1 <= pp0_w; pp1_s1 <= pp1_w; pp2_s1 <= pp2_w; pp3_s1 <= pp3_w;
                acc_s1 <= acc; cin_s1 <= cin;
            end
        end
    end

    // ---------------- stage 2: 128-bit product sum ----------------
    reg         v2;
    reg [127:0] prod_s2;
    reg [63:0]  acc_s2;
    reg         cin_s2;

    wire [127:0] prod_w = {64'd0, pp0_s1}
                        + ({64'd0, pp1_s1} << 32)
                        + ({64'd0, pp2_s1} << 32)
                        + ({64'd0, pp3_s1} << 64);

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            v2 <= 1'b0; prod_s2 <= 128'd0; acc_s2 <= 64'd0; cin_s2 <= 1'b0;
        end else if (flush) begin
            v2 <= 1'b0;
        end else begin
            v2 <= v1;
            if (v1) begin
                prod_s2 <= prod_w; acc_s2 <= acc_s1; cin_s2 <= cin_s1;
            end
        end
    end

    // ---------------- stage 3: accumulate + outputs ----------------
    reg v3;
    wire [64:0]  low_sum  = {1'b0, prod_s2[63:0]} + {1'b0, acc_s2} + {64'd0, cin_s2};
    wire [63:0]  hi_sum   = prod_s2[127:64] + {63'd0, low_sum[64]};

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            v3 <= 1'b0; lo <= 64'd0; hi <= 64'd0; cf <= 1'b0;
        end else if (flush) begin
            v3 <= 1'b0;
        end else begin
            v3 <= v2;
            if (v2) begin
                lo <= low_sum[63:0];
                hi <= hi_sum;
                cf <= (hi_sum != 64'd0);
            end
        end
    end

    assign out_valid = v3;
endmodule