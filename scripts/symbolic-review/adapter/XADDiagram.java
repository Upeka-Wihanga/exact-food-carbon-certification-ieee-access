package diagram;
public final class XADDiagram {
    private final xadd.XADD context;
    public final int number;
    public XADDiagram(xadd.XADD context, int number) {
        this.context = context;
        this.number = number;
    }
    public double evaluate() { return context.evaluate(number, new java.util.HashMap<>(), new java.util.HashMap<>()); }
    public XADDiagram xadd(int id) { return new XADDiagram(context, id); }
}
