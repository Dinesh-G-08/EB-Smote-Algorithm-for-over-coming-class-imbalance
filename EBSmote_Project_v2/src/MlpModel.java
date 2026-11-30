import java.util.Arrays;
import java.util.Random;

/**
 * Artificial neural network (multi-layer perceptron) for binary classification,
 * modelled on scikit-learn's MLPClassifier defaults: ReLU hidden layers, one logistic
 * output, log-loss + L2 (alpha=1e-4), Adam, mini-batch 200, up to 200 epochs, stop when the
 * training loss has not improved by 1e-4 for 10 epochs.
 * Paper search space: hidden_layer_sizes {(5),(10),(5,5),(10,10)}, learning_rate_init {0.001,0.01,0.1}.
 * Score = predicted probability of class 1, threshold 0.5.
 */
public class MlpModel implements Model {

    private final int[] hidden;
    private final double lr;
    private final long seed;
    private static final double ALPHA = 1e-4;
    private static final int BATCH = 200, MAX_EPOCHS = 200, PATIENCE = 10;
    private static final double TOL = 1e-4, B1 = 0.9, B2 = 0.999, EPS = 1e-8;

    private int[] sizes;
    private double[][][] w; // w[l][out][in]
    private double[][] b;   // b[l][out]

    public MlpModel(int[] hidden, double lr, long seed) {
        this.hidden = hidden;
        this.lr = lr;
        this.seed = seed;
    }

    @Override
    public void fit(double[][] x, int[] y) {
        int n = x.length, d = x[0].length;
        Random rnd = new Random(seed);
        sizes = new int[hidden.length + 2];
        sizes[0] = d;
        System.arraycopy(hidden, 0, sizes, 1, hidden.length);
        sizes[sizes.length - 1] = 1;
        int L = sizes.length - 1; // number of weight layers

        w = new double[L][][];
        b = new double[L][];
        double[][][] mw = new double[L][][], vw = new double[L][][];
        double[][] mb = new double[L][], vb = new double[L][];
        for (int l = 0; l < L; l++) {
            int in = sizes[l], out = sizes[l + 1];
            double factor = (l == L - 1) ? 2.0 : 6.0; // logistic output / relu hidden (Glorot, as sklearn)
            double bound = Math.sqrt(factor / (in + out));
            w[l] = new double[out][in];
            b[l] = new double[out];
            mw[l] = new double[out][in];
            vw[l] = new double[out][in];
            mb[l] = new double[out];
            vb[l] = new double[out];
            for (int o = 0; o < out; o++) {
                for (int i = 0; i < in; i++) w[l][o][i] = (rnd.nextDouble() * 2 - 1) * bound;
                b[l][o] = (rnd.nextDouble() * 2 - 1) * bound;
            }
        }

        int[] perm = new int[n];
        for (int i = 0; i < n; i++) perm[i] = i;
        int batch = Math.min(BATCH, n);

        double[][][] gw = new double[L][][];
        double[][] gb = new double[L][];
        for (int l = 0; l < L; l++) {
            gw[l] = new double[sizes[l + 1]][sizes[l]];
            gb[l] = new double[sizes[l + 1]];
        }
        double[][] act = new double[L + 1][];
        double[][] delta = new double[L][];
        for (int l = 0; l <= L; l++) act[l] = new double[sizes[l]];
        for (int l = 0; l < L; l++) delta[l] = new double[sizes[l + 1]];

        double best = Double.MAX_VALUE;
        int noImprove = 0;
        long t = 0;
        for (int epoch = 0; epoch < MAX_EPOCHS; epoch++) {
            for (int i = n - 1; i > 0; i--) { // shuffle
                int j = rnd.nextInt(i + 1);
                int tmp = perm[i]; perm[i] = perm[j]; perm[j] = tmp;
            }
            double lossSum = 0;
            for (int start = 0; start < n; start += batch) {
                int end = Math.min(n, start + batch);
                int bs = end - start;
                for (int l = 0; l < L; l++) {
                    for (double[] row : gw[l]) Arrays.fill(row, 0);
                    Arrays.fill(gb[l], 0);
                }
                for (int p = start; p < end; p++) {
                    int s = perm[p];
                    act[0] = x[s];
                    forward(act);
                    double out = act[L][0];
                    double eps = 1e-12;
                    lossSum += -(y[s] * Math.log(Math.max(out, eps)) + (1 - y[s]) * Math.log(Math.max(1 - out, eps)));
                    delta[L - 1][0] = out - y[s];
                    for (int l = L - 1; l >= 0; l--) {
                        double[] a = act[l];
                        for (int o = 0; o < sizes[l + 1]; o++) {
                            double dl = delta[l][o];
                            gb[l][o] += dl;
                            double[] g = gw[l][o];
                            for (int i = 0; i < sizes[l]; i++) g[i] += dl * a[i];
                        }
                        if (l > 0) {
                            for (int i = 0; i < sizes[l]; i++) {
                                double sum = 0;
                                for (int o = 0; o < sizes[l + 1]; o++) sum += w[l][o][i] * delta[l][o];
                                delta[l - 1][i] = act[l][i] > 0 ? sum : 0; // relu'
                            }
                        }
                    }
                }
                // Adam step (gradient = mean over batch + L2 term)
                t++;
                double c1 = 1 - Math.pow(B1, t), c2 = 1 - Math.pow(B2, t);
                for (int l = 0; l < L; l++) {
                    for (int o = 0; o < sizes[l + 1]; o++) {
                        for (int i = 0; i < sizes[l]; i++) {
                            double g = (gw[l][o][i] + ALPHA * w[l][o][i]) / bs; // sklearn: (X'delta + alpha*W)/batch
                            mw[l][o][i] = B1 * mw[l][o][i] + (1 - B1) * g;
                            vw[l][o][i] = B2 * vw[l][o][i] + (1 - B2) * g * g;
                            w[l][o][i] -= lr * (mw[l][o][i] / c1) / (Math.sqrt(vw[l][o][i] / c2) + EPS);
                        }
                        double g = gb[l][o] / bs;
                        mb[l][o] = B1 * mb[l][o] + (1 - B1) * g;
                        vb[l][o] = B2 * vb[l][o] + (1 - B2) * g * g;
                        b[l][o] -= lr * (mb[l][o] / c1) / (Math.sqrt(vb[l][o] / c2) + EPS);
                    }
                }
            }
            double loss = lossSum / n;
            if (loss > best - TOL) noImprove++; else noImprove = 0;
            if (loss < best) best = loss;
            if (noImprove >= PATIENCE) break;
        }
    }

    private void forward(double[][] act) {
        int L = sizes.length - 1;
        for (int l = 0; l < L; l++) {
            double[] in = act[l];
            for (int o = 0; o < sizes[l + 1]; o++) {
                double s = b[l][o];
                double[] wr = w[l][o];
                for (int i = 0; i < in.length; i++) s += wr[i] * in[i];
                act[l + 1][o] = (l == L - 1) ? 1.0 / (1.0 + Math.exp(-s)) : Math.max(0, s);
            }
        }
    }

    @Override
    public double[] scores(double[][] q) {
        int L = sizes.length - 1;
        double[][] act = new double[L + 1][];
        for (int l = 1; l <= L; l++) act[l] = new double[sizes[l]];
        double[] out = new double[q.length];
        for (int i = 0; i < q.length; i++) {
            act[0] = q[i];
            forward(act);
            out[i] = act[L][0];
        }
        return out;
    }

    @Override
    public double threshold() {
        return 0.5;
    }

    @Override
    public String describe() {
        return "hidden=" + Arrays.toString(hidden).replace(" ", "") + ";lr=" + lr;
    }
}
