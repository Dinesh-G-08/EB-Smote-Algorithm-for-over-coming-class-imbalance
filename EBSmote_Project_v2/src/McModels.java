import java.util.Arrays;
import java.util.function.Supplier;

/** A classifier for K >= 2 classes (labels 0..K-1). scores() has one column per class; prediction = argmax. */
interface McModel {

    void fit(double[][] x, int[] y, int k);

    /** [row][class] score, higher = more likely that class (probabilities for the tree / ANN, decision values for the SVM) */
    double[][] scores(double[][] x);

    String describe();

    /** index of the largest score; ties go to the lowest class index (same rule as numpy.argmax) */
    static int[] predict(double[][] s) {
        int[] p = new int[s.length];
        for (int i = 0; i < s.length; i++) {
            int b = 0;
            for (int c = 1; c < s[i].length; c++) if (s[i][c] > s[i][b]) b = c;
            p[i] = b;
        }
        return p;
    }
}

/**
 * Multiclass CART decision tree (Gini impurity), the K-class version of DecisionTree.java.
 * max_depth (0 = None) and min_samples_split as in the paper's grid; the score of a class is its fraction in the leaf.
 */
final class McTree implements McModel {

    private static final class Node {
        int feature = -1;
        double threshold;
        Node left, right;
        double[] dist;
    }

    private final int maxDepth, minSplit;
    private Node root;
    private double[][] x;
    private int[] y;
    private int k;

    McTree(int maxDepth, int minSplit) {
        this.maxDepth = maxDepth;
        this.minSplit = Math.max(2, minSplit);
    }

    @Override
    public void fit(double[][] data, int[] labels, int classes) {
        x = data;
        y = labels;
        k = classes;
        int[] idx = new int[data.length];
        for (int i = 0; i < idx.length; i++) idx[i] = i;
        root = build(idx, 0);
        x = null;
        y = null;
    }

    private Node build(int[] idx, int depth) {
        int n = idx.length;
        int[] cnt = new int[k];
        for (int i : idx) cnt[y[i]]++;
        Node node = new Node();
        node.dist = new double[k];
        int nonZero = 0;
        for (int c = 0; c < k; c++) {
            node.dist[c] = (double) cnt[c] / n;
            if (cnt[c] > 0) nonZero++;
        }
        if (n < minSplit || nonZero == 1 || (maxDepth > 0 && depth >= maxDepth)) return node;

        int d = x[0].length;
        double best = Double.MAX_VALUE, bestThr = 0;
        int bestF = -1;
        for (int f = 0; f < d; f++) {
            int[] ord = idx.clone();
            double[] key = new double[n];
            for (int i = 0; i < n; i++) key[i] = x[ord[i]][f];
            DecisionTree.sortByKey(ord, key.clone());
            int[] lc = new int[k];
            int[] rc = cnt.clone();
            for (int s = 0; s < n - 1; s++) {
                int cls = y[ord[s]];
                lc[cls]++;
                rc[cls]--;
                double v = x[ord[s]][f], vn = x[ord[s + 1]][f];
                if (v == vn) continue;
                int ln = s + 1, rn = n - ln;
                double gl = 0, gr = 0;
                for (int c = 0; c < k; c++) {
                    double pl = (double) lc[c] / ln, pr = (double) rc[c] / rn;
                    gl += pl * pl;
                    gr += pr * pr;
                }
                double score = ln * (1 - gl) + rn * (1 - gr);
                if (score < best) {
                    best = score;
                    bestF = f;
                    double t = (v + vn) / 2.0;
                    bestThr = (t >= vn) ? v : t;
                }
            }
        }
        if (bestF < 0) return node;
        int ln = 0;
        for (int i : idx) if (x[i][bestF] <= bestThr) ln++;
        int[] lo = new int[ln], ro = new int[n - ln];
        int a = 0, b = 0;
        for (int i : idx) if (x[i][bestF] <= bestThr) lo[a++] = i; else ro[b++] = i;
        node.feature = bestF;
        node.threshold = bestThr;
        node.left = build(lo, depth + 1);
        node.right = build(ro, depth + 1);
        return node;
    }

    @Override
    public double[][] scores(double[][] q) {
        double[][] out = new double[q.length][];
        for (int i = 0; i < q.length; i++) {
            Node nd = root;
            while (nd.feature >= 0) nd = q[i][nd.feature] <= nd.threshold ? nd.left : nd.right;
            out[i] = nd.dist.clone();
        }
        return out;
    }

    @Override
    public String describe() {
        return "max_depth=" + (maxDepth == 0 ? "None" : String.valueOf(maxDepth)) + ";min_samples_split=" + minSplit;
    }
}

/** One-vs-rest wrapper: K binary models (class c = 1, rest = 0); column c of the scores is model c's score. */
final class McOvr implements McModel {

    private final Supplier<Model> factory;
    private Model[] models;
    private String desc = "";

    McOvr(Supplier<Model> factory) {
        this.factory = factory;
    }

    @Override
    public void fit(double[][] x, int[] y, int k) {
        models = new Model[k];
        for (int c = 0; c < k; c++) {
            int[] yb = new int[y.length];
            for (int i = 0; i < y.length; i++) yb[i] = y[i] == c ? 1 : 0;
            models[c] = factory.get();
            models[c].fit(x, yb);
        }
        desc = models[0].describe() + ";one-vs-rest";
    }

    @Override
    public double[][] scores(double[][] q) {
        double[][] out = new double[q.length][models.length];
        for (int c = 0; c < models.length; c++) {
            double[] s = models[c].scores(q);
            for (int i = 0; i < q.length; i++) out[i][c] = s[i];
        }
        return out;
    }

    @Override
    public String describe() {
        return desc;
    }
}
