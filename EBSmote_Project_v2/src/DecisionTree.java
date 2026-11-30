import java.util.Arrays;

/**
 * CART decision tree (Gini impurity), like sklearn's DecisionTreeClassifier.
 * Hyper-parameters searched in the paper: max_depth {2,4,6,None}, min_samples_split {2,4,8,16}.
 * Score = fraction of class-1 training samples in the leaf (predict_proba), threshold 0.5.
 *
 * Features are pre-sorted once; every split partitions the sorted lists, so a level
 * of the tree costs O(n * d).
 */
public class DecisionTree implements Model {

    private final int maxDepth;      // 0 = unlimited (None)
    private final int minSplit;

    private double[][] col;          // col[f][sample]
    private int[] y;
    private int[] feature = new int[64];
    private double[] threshold = new double[64];
    private int[] left = new int[64];
    private int[] right = new int[64];
    private double[] prob = new double[64];
    private int nodes;
    private boolean[] goesLeft;

    public DecisionTree(int maxDepth, int minSplit) {
        this.maxDepth = maxDepth;
        this.minSplit = Math.max(2, minSplit);
    }

    @Override
    public void fit(double[][] x, int[] labels) {
        int n = x.length, d = x[0].length;
        this.y = labels;
        col = new double[d][n];
        for (int i = 0; i < n; i++)
            for (int f = 0; f < d; f++)
                col[f][i] = x[i][f];
        int[][] order = new int[d][n];
        for (int f = 0; f < d; f++) {
            int[] idx = new int[n];
            for (int i = 0; i < n; i++) idx[i] = i;
            sortByKey(idx, col[f].clone());
            order[f] = idx;
        }
        goesLeft = new boolean[n];
        nodes = 0;
        build(order, n, 0);
        col = null;
        goesLeft = null;
    }

    private int newNode() {
        if (nodes == feature.length) {
            int c = nodes * 2;
            feature = Arrays.copyOf(feature, c);
            threshold = Arrays.copyOf(threshold, c);
            left = Arrays.copyOf(left, c);
            right = Arrays.copyOf(right, c);
            prob = Arrays.copyOf(prob, c);
        }
        return nodes++;
    }

    private int build(int[][] order, int n, int depth) {
        int id = newNode();
        int pos = 0;
        for (int i = 0; i < n; i++) pos += y[order[0][i]];
        prob[id] = (double) pos / n;
        feature[id] = -1;

        if (n < minSplit || pos == 0 || pos == n || (maxDepth > 0 && depth >= maxDepth))
            return id;

        int d = order.length;
        double bestScore = Double.MAX_VALUE; // lower = better (weighted child impurity * n)
        int bestF = -1;
        double bestThr = 0;
        for (int f = 0; f < d; f++) {
            int[] arr = order[f];
            double[] c = col[f];
            int ln = 0, lp = 0;
            for (int k = 0; k < n - 1; k++) {
                int s = arr[k];
                ln++;
                lp += y[s];
                double v = c[s], vn = c[arr[k + 1]];
                if (v == vn) continue;
                int rn = n - ln, rp = pos - lp;
                double pl = (double) lp / ln, pr = (double) rp / rn;
                double score = ln * 2 * pl * (1 - pl) + rn * 2 * pr * (1 - pr);
                if (score < bestScore) {
                    bestScore = score;
                    bestF = f;
                    double t = (v + vn) / 2.0;
                    bestThr = (t >= vn) ? v : t; // guard against rounding up to vn
                }
            }
        }
        if (bestF < 0) return id; // all remaining samples identical

        int ln = 0;
        double[] c = col[bestF];
        for (int i = 0; i < n; i++) {
            int s = order[0][i];
            boolean gl = c[s] <= bestThr;
            goesLeft[s] = gl;
            if (gl) ln++;
        }
        int rn = n - ln;
        int[][] lo = new int[d][ln];
        int[][] ro = new int[d][rn];
        for (int f = 0; f < d; f++) {
            int a = 0, b = 0;
            int[] arr = order[f];
            for (int i = 0; i < n; i++) {
                int s = arr[i];
                if (goesLeft[s]) lo[f][a++] = s; else ro[f][b++] = s;
            }
        }
        feature[id] = bestF;
        threshold[id] = bestThr;
        int l = build(lo, ln, depth + 1);
        int r = build(ro, rn, depth + 1);
        left[id] = l;
        right[id] = r;
        return id;
    }

    @Override
    public double[] scores(double[][] x) {
        double[] out = new double[x.length];
        for (int i = 0; i < x.length; i++) {
            int node = 0;
            while (feature[node] >= 0)
                node = x[i][feature[node]] <= threshold[node] ? left[node] : right[node];
            out[i] = prob[node];
        }
        return out;
    }

    @Override
    public double threshold() {
        return 0.5;
    }

    @Override
    public String describe() {
        return "max_depth=" + (maxDepth == 0 ? "None" : String.valueOf(maxDepth)) + ";min_samples_split=" + minSplit;
    }

    /** Sort idx by key ascending (parallel quicksort on primitive arrays; much faster than boxed sort). */
    static void sortByKey(int[] idx, double[] key) {
        quick(idx, key, 0, idx.length - 1);
    }

    private static void quick(int[] idx, double[] key, int lo, int hi) {
        while (hi - lo > 16) {
            double pivot = median3(key[lo], key[(lo + hi) >>> 1], key[hi]);
            int i = lo, j = hi;
            while (i <= j) {
                while (key[i] < pivot) i++;
                while (key[j] > pivot) j--;
                if (i <= j) {
                    double tk = key[i]; key[i] = key[j]; key[j] = tk;
                    int ti = idx[i]; idx[i] = idx[j]; idx[j] = ti;
                    i++;
                    j--;
                }
            }
            if (j - lo < hi - i) {
                quick(idx, key, lo, j);
                lo = i;
            } else {
                quick(idx, key, i, hi);
                hi = j;
            }
        }
        for (int a = lo + 1; a <= hi; a++) { // insertion sort
            double k = key[a];
            int v = idx[a];
            int b = a - 1;
            while (b >= lo && key[b] > k) {
                key[b + 1] = key[b];
                idx[b + 1] = idx[b];
                b--;
            }
            key[b + 1] = k;
            idx[b + 1] = v;
        }
    }

    private static double median3(double a, double b, double c) {
        if (a > b) { double t = a; a = b; b = t; }
        if (b > c) { b = c; }
        return a > b ? a : b;
    }
}
