// div_seq.v - unsigned restoring divider, 1 bit/cycle, W cycles. Caller guarantees den != 0.
module div_seq #(parameter W = 48) (
    input  wire         clk,
    input  wire         rst,
    input  wire         start,
    input  wire [W-1:0] num,
    input  wire [W-1:0] den,
    output reg          busy,
    output reg          done,
    output wire [W-1:0] quo
);
    reg [W:0]   rem;
    reg [W-1:0] q, d;
    reg [7:0]   cnt;
    wire [W:0]  sh  = {rem[W-1:0], q[W-1]};
    wire [W:0]  sub = sh - {1'b0, d};
    assign quo = q;

    always @(posedge clk) begin
        done <= 1'b0;
        if (rst) begin
            busy <= 1'b0;
        end else if (start && !busy) begin
            q <= num; d <= den; rem <= 0; cnt <= W; busy <= 1'b1;
        end else if (busy) begin
            if (!sub[W]) begin rem <= sub; q <= {q[W-2:0], 1'b1}; end
            else         begin rem <= sh;  q <= {q[W-2:0], 1'b0}; end
            cnt <= cnt - 1'b1;
            if (cnt == 8'd1) begin busy <= 1'b0; done <= 1'b1; end
        end
    end
endmodule
