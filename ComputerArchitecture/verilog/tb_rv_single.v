module tb_rv_single;

reg clk;
reg rst;
wire [31:0] pc_out;
wire out_valid;
wire [31:0] out_value;

initial begin
    $from_myhdl(
        clk,
        rst
    );
    $to_myhdl(
        pc_out,
        out_valid,
        out_value
    );
end

rv_single dut(
    clk,
    rst,
    pc_out,
    out_valid,
    out_value
);

endmodule
