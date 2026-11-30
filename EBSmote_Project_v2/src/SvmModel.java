import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

/**
 * C-SVC (binary) trained with an SMO solver that follows LIBSVM
 * (second-order working-set selection, shrinking omitted, kernel-row LRU cache).
 * Paper search space: C {0.1,1,5,10}, kernel {linear, rbf, sigmoid}.
 * gamma = "scale" = 1 / (n_features * var(X)), coef0 = 0 (scikit-learn defaults).
 * Score = decision function value, threshold 0.
 */
public class SvmModel implements Model {

    public enum Kernel { LINEAR, RBF, SIGMOID }

    private static final double TAU = 1e-12;
    private static final double EPS = 1e-3;
    private static final int MAX_ITER = 100_000;
    private static final long CACHE_BYTES = 64L * 1024 * 1024;

    private final double c;
    private final Kernel kernel;

    private double gamma;
    private double[][] sv;     // support vectors
    private int[] svIdx = new int[0]; // their row indices in the training data
    private double[] svCoef;   // alpha_i * y_i
    private double rho;
    private int lastIter;
    public String debug() { return "nSV=" + (sv == null ? 0 : sv.length) + " rho=" + rho + " iter=" + lastIter + " gamma=" + gamma; }
    private boolean noBoth;    // training data had only one class
    private int onlyClass;

    // training-time state
    private double[][] x;
    private double[] qd;       // K(i,i)
    private Map<Integer, float[]> cache;
    private int cacheRows;

    public SvmModel(double c, Kernel kernel) {
        this.c = c;
        this.kernel = kernel;
    }

    @Override
    public void fit(double[][] data, int[] labels) {
        int n = data.length, d = data[0].length;
        int pos = 0;
        for (int v : labels) pos += v;
        if (pos == 0 || pos == n) {
            noBoth = true;
            onlyClass = pos == 0 ? 0 : 1;
            return;
        }
        x = data;
        double mean = 0, sq = 0;
        for (double[] r : data)
            for (double v : r) {
                mean += v;
                sq += v * v;
            }
        double cnt = (double) n * d;
        mean /= cnt;
        double var = sq / cnt - mean * mean;
        gamma = var > 0 ? 1.0 / (d * var) : 1.0 / d;

        int[] y = new int[n];
        for (int i = 0; i < n; i++) y[i] = labels[i] == 1 ? 1 : -1;
        qd = new double[n];
        for (int i = 0; i < n; i++) qd[i] = k(x[i], x[i]);
        cacheRows = (int) Math.max(2, Math.min(n, CACHE_BYTES / (4L * n)));
        cache = new LinkedHashMap<Integer, float[]>(16, 0.75f, true) {
            @Override
            protected boolean removeEldestEntry(Map.Entry<Integer, float[]> e) {
                return size() > cacheRows;
            }
        };

        double[] alpha = new double[n];
        double[] g = new double[n];
        java.util.Arrays.fill(g, -1.0);

        int iter = 0;
        while (iter++ < MAX_ITER) {
            // ---- working set selection (WSS 3) ----
            double gmax = -Double.MAX_VALUE;
            int i = -1;
            for (int t = 0; t < n; t++) {
                boolean up = y[t] == 1 ? alpha[t] < c : alpha[t] > 0;
                if (up && -y[t] * g[t] >= gmax) {
                    gmax = -y[t] * g[t];
                    i = t;
                }
            }
            if (i < 0) break;
            float[] ki = row(i);
            double gmax2 = -Double.MAX_VALUE;
            int j = -1;
            double objMin = Double.MAX_VALUE;
            for (int t = 0; t < n; t++) {
                boolean low = y[t] == 1 ? alpha[t] > 0 : alpha[t] < c;
                if (!low) continue;
                double yg = y[t] * g[t];
                if (yg >= gmax2) gmax2 = yg;
                double gradDiff = gmax + yg;
                if (gradDiff > 0) {
                    double quad = qd[i] + qd[t] - 2.0 * ki[t]; // curvature along the feasible direction
                    double od = quad > 0 ? -(gradDiff * gradDiff) / quad : -(gradDiff * gradDiff) / TAU;
                    if (od <= objMin) {
                        objMin = od;
                        j = t;
                    }
                }
            }
            if (gmax + gmax2 < EPS || j < 0) break;

            // ---- update alpha_i, alpha_j (two-variable sub-problem) ----
            float[] kj = row(j);
            double qij = y[i] * y[j] * ki[j];
            double oldAi = alpha[i], oldAj = alpha[j];
            if (y[i] != y[j]) {
                double quad = qd[i] + qd[j] + 2 * qij;
                if (quad <= 0) quad = TAU;
                double delta = (-g[i] - g[j]) / quad;
                double diff = alpha[i] - alpha[j];
                alpha[i] += delta;
                alpha[j] += delta;
                if (diff > 0) {
                    if (alpha[j] < 0) { alpha[j] = 0; alpha[i] = diff; }
                } else {
                    if (alpha[i] < 0) { alpha[i] = 0; alpha[j] = -diff; }
                }
                if (diff > 0) { // C_i - C_j == 0
                    if (alpha[i] > c) { alpha[i] = c; alpha[j] = c - diff; }
                } else {
                    if (alpha[j] > c) { alpha[j] = c; alpha[i] = c + diff; }
                }
            } else {
                double quad = qd[i] + qd[j] - 2 * qij;
                if (quad <= 0) quad = TAU;
                double delta = (g[i] - g[j]) / quad;
                double sum = alpha[i] + alpha[j];
                alpha[i] -= delta;
                alpha[j] += delta;
                if (sum > c) {
                    if (alpha[i] > c) { alpha[i] = c; alpha[j] = sum - c; }
                } else {
                    if (alpha[j] < 0) { alpha[j] = 0; alpha[i] = sum; }
                }
                if (sum > c) {
                    if (alpha[j] > c) { alpha[j] = c; alpha[i] = sum - c; }
                } else {
                    if (alpha[i] < 0) { alpha[i] = 0; alpha[j] = sum; }
                }
            }
            double dAi = alpha[i] - oldAi, dAj = alpha[j] - oldAj;
            for (int t = 0; t < n; t++)
                g[t] += y[t] * (y[i] * ki[t] * dAi + y[j] * kj[t] * dAj);
        }

        lastIter = iter;
        // ---- rho ----
        double ub = Double.MAX_VALUE, lb = -Double.MAX_VALUE, sumFree = 0;
        int nFree = 0;
        for (int t = 0; t < n; t++) {
            double yg = y[t] * g[t];
            if (alpha[t] >= c) {
                if (y[t] == -1) ub = Math.min(ub, yg); else lb = Math.max(lb, yg);
            } else if (alpha[t] <= 0) {
                if (y[t] == 1) ub = Math.min(ub, yg); else lb = Math.max(lb, yg);
            } else {
                nFree++;
                sumFree += yg;
            }
        }
        rho = nFree > 0 ? sumFree / nFree : (ub + lb) / 2;

        List<double[]> svs = new ArrayList<>();
        List<Double> coef = new ArrayList<>();
        List<Integer> idxs = new ArrayList<>();
        for (int t = 0; t < n; t++)
            if (alpha[t] > 0) {
                svs.add(x[t]);
                coef.add(alpha[t] * y[t]);
                idxs.add(t);
            }
        svIdx = new int[idxs.size()];
        for (int t = 0; t < svIdx.length; t++) svIdx[t] = idxs.get(t);
        sv = svs.toArray(new double[0][]);
        svCoef = new double[coef.size()];
        for (int t = 0; t < svCoef.length; t++) svCoef[t] = coef.get(t);

        x = null;
        cache = null;
        qd = null;
    }

    /** Row indices (in the training data given to fit) of the support vectors. */
    public int[] supportIndices() {
        return svIdx;
    }

    private float[] row(int i) {
        float[] r = cache.get(i);
        if (r == null) {
            r = new float[x.length];
            double[] xi = x[i];
            for (int t = 0; t < r.length; t++) r[t] = (float) k(xi, x[t]);
            cache.put(i, r);
        }
        return r;
    }

    private double k(double[] a, double[] b) {
        switch (kernel) {
            case LINEAR:
                return dot(a, b);
            case SIGMOID:
                return Math.tanh(gamma * dot(a, b));
            default: {
                double s = 0;
                for (int i = 0; i < a.length; i++) {
                    double df = a[i] - b[i];
                    s += df * df;
                }
                return Math.exp(-gamma * s);
            }
        }
    }

    private static double dot(double[] a, double[] b) {
        double s = 0;
        for (int i = 0; i < a.length; i++) s += a[i] * b[i];
        return s;
    }

    @Override
    public double[] scores(double[][] q) {
        double[] out = new double[q.length];
        if (noBoth) {
            java.util.Arrays.fill(out, onlyClass == 1 ? 1.0 : -1.0);
            return out;
        }
        for (int i = 0; i < q.length; i++) {
            double s = -rho;
            for (int t = 0; t < sv.length; t++) s += svCoef[t] * k(sv[t], q[i]);
            out[i] = s;
        }
        return out;
    }

    @Override
    public double threshold() {
        return 0.0;
    }

    @Override
    public String describe() {
        return "C=" + c + ";kernel=" + kernel.name().toLowerCase();
    }
}
