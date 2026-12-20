import diagram.SymbolicResolutionIntegrator;
import diagram.Variable;
import diagram.XADDiagram;
import xadd.ExprLib;
import xadd.XADD;

public final class KnownAnswer {
    private static int gate(XADD ctx, String expression, int yes) {
        int variable = ctx.getVarIndex(ctx.new ExprDec(ExprLib.CompExpr.ParseCompExpr(expression)), true);
        return ctx.getINodeCanon(variable, ctx.ZERO, yes);
    }
    private static int box(XADD ctx, String key, int yes) {
        return gate(ctx, key + " >= 0", gate(ctx, key + " <= 1", yes));
    }
    private static int integrate(XADD ctx, int diagram, String key) {
        return new SymbolicResolutionIntegrator(ctx, false)
                .integrate(new XADDiagram(ctx, diagram), Variable.real(key)).number;
    }
    public static void main(String[] args) {
        XADD ctx = new XADD();
        int less = integrate(ctx, box(ctx, "y", gate(ctx, "y < x", ctx.ONE)), "y");
        int greater = integrate(ctx, box(ctx, "y", gate(ctx, "y > x", ctx.ONE)), "y");
        int adaptive = integrate(ctx, box(ctx, "x", ctx.apply(less, greater, XADD.MAX)), "x");
        double score = new XADDiagram(ctx, adaptive).evaluate();
        if (Math.abs(score - 0.75) > 1e-12) throw new AssertionError(score);
        System.out.println("PUBLISHED_BOUND_RESOLUTION_ADAPTIVE_SCORE=" + score);
    }
}
