
`timescale 1ns/10ps
module tb;
    reg clk = 0, rst = 1, clear = 0;
    reg signed [7:0] a_in = 0, b_in = 0;
    wire signed [7:0] a_out, b_out;
    wire signed [31:0] acc;
    systolic_pe dut(.clk(clk), .rst(rst), .clear(clear), .a_in(a_in), .b_in(b_in),
                    .a_out(a_out), .b_out(b_out), .acc(acc));
    always #5 clk = ~clk;
    initial begin
        #12 rst = 0;
        a_in = 3;    b_in = 4;   #10;      // acc = 12
        a_in = -5;   b_in = 6;   #10;      // acc = -18
        a_in = -128; b_in = -128; #10;     // acc = 16366
        $display("acc = %d", acc);
        $finish;
    end
endmodule
