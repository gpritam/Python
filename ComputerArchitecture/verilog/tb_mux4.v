module tb_mux4;

reg [7:0] d0;
reg [7:0] d1;
reg [7:0] d2;
reg [7:0] d3;
reg [1:0] sel;
wire [7:0] y;

initial begin
    $from_myhdl(
        d0,
        d1,
        d2,
        d3,
        sel
    );
    $to_myhdl(
        y
    );
end

mux4 dut(
    d0,
    d1,
    d2,
    d3,
    sel,
    y
);

endmodule
