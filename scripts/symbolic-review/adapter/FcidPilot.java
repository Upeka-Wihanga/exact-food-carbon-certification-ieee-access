import diagram.SymbolicResolutionIntegrator;
import diagram.Variable;
import diagram.XADDiagram;
import java.math.BigDecimal;
import java.nio.file.Files;
import java.nio.file.Paths;
import xadd.ExprLib;
import xadd.XADD;

public final class FcidPilot {
    private static int gate(XADD ctx, String expression, int yes) {
        if (yes == ctx.ZERO) return yes;
        int condition = ctx.getVarIndex(ctx.new ExprDec(ExprLib.CompExpr.ParseCompExpr(expression)), true);
        if (condition == 0) throw new AssertionError("Unexpected constant constraint");
        return ctx.getINodeCanon(condition, ctx.ZERO, yes);
    }
    private static int unit(XADD ctx, String key, int yes) {
        return gate(ctx, key + " >= 0", gate(ctx, key + " <= 1", yes));
    }
    private static int integrate(XADD ctx, String key, int diagram) {
        if (diagram == ctx.ZERO) return diagram;
        return new SymbolicResolutionIntegrator(ctx, false)
                .integrate(new XADDiagram(ctx, unit(ctx, key, diagram)), Variable.real(key)).number;
    }
    private static String number(double value) {
        return BigDecimal.valueOf(value).toPlainString();
    }
    private static int region(XADD ctx, String[] fields, int dimension, int node) {
        for (int i = 1; i < fields.length; i++) {
            String[] coefficients = fields[i].split(",");
            double a = Double.parseDouble(coefficients[0]);
            double b = Double.parseDouble(coefficients[1]);
            double c = Double.parseDouble(coefficients[2]);
            if (a == 0 && b == 0) {
                if (c >= 0) return ctx.ZERO;
                continue;
            }
            node = gate(ctx, "(" + number(a) + " * x) + (" + number(b) + " * y) < "
                        + number(-c), node);
        }
        return node;
    }
    public static void main(String[] args) throws Exception {
        XADD ctx = null;
        String name = null;
        int action = 0, best = 0, option = 0, dim = 0;
        boolean firstFactor = false;
        double probability = 0;
        long start = 0;
        for (String line : Files.readAllLines(Paths.get(args[0]))) {
            String[] f = line.split("\t");
            switch (f[0]) {
                case "action":
                    start = System.nanoTime();
                    ctx = new XADD();
                    name = f[1];
                    firstFactor = f[2].equals("1");
                    action = ctx.ZERO;
                    break;
                case "row":
                    probability = Double.parseDouble(f[1]);
                    best = ctx.ZERO;
                    break;
                case "option":
                    option = ctx.ZERO;
                    break;
                case "event":
                    dim = Integer.parseInt(f[1]);
                    int weight = ctx.getTermNode(new ExprLib.DoubleExpr(Double.parseDouble(f[2])));
                    int positive = region(ctx, f[3].split(";"), dim, weight);
                    int negative = region(ctx, f[4].split(";"), dim, weight);
                    int term = ctx.apply(positive, negative, XADD.MAX);
                    if (dim > (firstFactor ? 1 : 0)) term = integrate(ctx, "y", term);
                    option = ctx.apply(option, term, XADD.SUM);
                    break;
                case "endoption":
                    best = ctx.apply(best, option, XADD.MAX);
                    break;
                case "endrow":
                    int rowWeight = ctx.getTermNode(new ExprLib.DoubleExpr(probability));
                    action = ctx.apply(action, ctx.apply(best, rowWeight, XADD.PROD), XADD.SUM);
                    break;
                case "end":
                    if (firstFactor) action = integrate(ctx, "x", action);
                    double score = new XADDiagram(ctx, action).evaluate();
                    System.out.println("SCORE\t" + name + "\t" + score + "\t" + (System.nanoTime() - start));
                    break;
                default:
                    throw new IllegalArgumentException(line);
            }
        }
    }
}
