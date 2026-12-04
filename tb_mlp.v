`timescale 1ns/1ps
// Checks mlp_top against golden values from scripts/gen_mlp_vectors.py (run in the vector dir).
module tb_mlp;
    reg clk = 0; always #2 clk = ~clk;
    reg rst = 1, in_valid = 0;
    reg [31:0] xm [0:7]; reg [31:0] em [0:1];
    reg [8*32-1:0] feat;
    wire ov; wire [1:0] cls; wire signed [16:0] margin; wire [15:0] ovf;
    integer i, cyc;
    mlp_top u(.clk(clk),.rst(rst),.in_valid(in_valid),.feat_flat(feat),.out_valid(ov),
              .cls(cls),.margin(margin),.overflow_total(ovf));
    initial begin
        $readmemh("x.mem", xm); $readmemh("expected.mem", em);
        for (i = 0; i < 8; i = i + 1) feat[i*32 +: 32] = xm[i];
        repeat (3) @(posedge clk); #1 rst = 0;
        @(posedge clk); #1 in_valid = 1; cyc = 0; @(posedge clk); #1 in_valid = 0;
        while (!ov) begin @(posedge clk); cyc = cyc + 1; end
        $display("cls=%0d margin=%0d latency_cycles=%0d overflows=%0d", cls, margin, cyc, ovf);
        if (cls == em[0][1:0] && margin == em[1] && ovf == 0) $display("TB_MLP PASS");
        else $display("TB_MLP FAIL expected cls=%0d margin=%0d", em[0], em[1]);
        $finish;
    end
endmodule
