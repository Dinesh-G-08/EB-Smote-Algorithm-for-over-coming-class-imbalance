import java.util.Random;

/**
 * Small dense network (ReLU hidden layers, linear output) with per-sample forward/backward and Adam.
 * Used by the TVAE and CTGAN oversamplers. Not thread-safe (caches activations): one instance per task.
 *
 * Usage per sample: forward(in) -> backward(gradOut) accumulates gradients and returns d loss / d input.
 * After a mini-batch call step(...) (gradients are averaged over the batch) which also clears them.
 */
final class Net {
    private final int[] sz;
    private final double[][][] w, gw, mw, vw;
    private final double[][] b, gb, mb, vb;
    private final double[][] act;
    private long t = 0;

    Net(int[] sizes, Random rnd) {
        sz = sizes.clone();
        int L = sz.length - 1;
        w = new double[L][][];
        gw = new double[L][][];
        mw = new double[L][][];
        vw = new double[L][][];
        b = new double[L][];
        gb = new double[L][];
        mb = new double[L][];
        vb = new double[L][];
        act = new double[L + 1][];
        for (int l = 0; l <= L; l++) act[l] = new double[sz[l]];
        for (int l = 0; l < L; l++) {
            int in = sz[l], out = sz[l + 1];
            w[l] = new double[out][in];
            gw[l] = new double[out][in];
            mw[l] = new double[out][in];
            vw[l] = new double[out][in];
            b[l] = new double[out];
            gb[l] = new double[out];
            mb[l] = new double[out];
            vb[l] = new double[out];
            double bound = Math.sqrt(6.0 / (in + out));
            for (int o = 0; o < out; o++)
                for (int i = 0; i < in; i++) w[l][o][i] = (rnd.nextDouble() * 2 - 1) * bound;
        }
    }

    /** Returns a copy of the output layer. */
    double[] forward(double[] in) {
        int L = sz.length - 1;
        act[0] = in;
        for (int l = 0; l < L; l++) {
            double[] a = act[l], o = act[l + 1];
            for (int j = 0; j < sz[l + 1]; j++) {
                double s = b[l][j];
                double[] wr = w[l][j];
                for (int i = 0; i < a.length; i++) s += wr[i] * a[i];
                o[j] = (l == L - 1) ? s : Math.max(0, s);
            }
        }
        return act[L].clone();
    }

    /** Accumulates gradients for the last forward() call; returns d loss / d input. */
    double[] backward(double[] gradOut) {
        int L = sz.length - 1;
        double[] delta = gradOut.clone();
        double[] gin = null;
        for (int l = L - 1; l >= 0; l--) {
            double[] a = act[l];
            gin = new double[sz[l]];
            for (int j = 0; j < sz[l + 1]; j++) {
                double d = delta[j];
                gb[l][j] += d;
                double[] g = gw[l][j], wr = w[l][j];
                for (int i = 0; i < a.length; i++) {
                    g[i] += d * a[i];
                    gin[i] += d * wr[i];
                }
            }
            if (l > 0) {
                for (int i = 0; i < gin.length; i++) if (act[l][i] <= 0) gin[i] = 0; // relu'
                delta = gin;
            }
        }
        return gin;
    }

    void zeroGrad() {
        for (int l = 0; l < gw.length; l++) {
            for (double[] r : gw[l]) java.util.Arrays.fill(r, 0);
            java.util.Arrays.fill(gb[l], 0);
        }
    }

    /** Adam step with gradients averaged over `batch` samples; clears the gradients. */
    void step(double lr, double b1, double b2, int batch) {
        t++;
        double c1 = 1 - Math.pow(b1, t), c2 = 1 - Math.pow(b2, t);
        for (int l = 0; l < w.length; l++) {
            for (int o = 0; o < sz[l + 1]; o++) {
                for (int i = 0; i < sz[l]; i++) {
                    double g = gw[l][o][i] / batch;
                    mw[l][o][i] = b1 * mw[l][o][i] + (1 - b1) * g;
                    vw[l][o][i] = b2 * vw[l][o][i] + (1 - b2) * g * g;
                    w[l][o][i] -= lr * (mw[l][o][i] / c1) / (Math.sqrt(vw[l][o][i] / c2) + 1e-8);
                }
                double g = gb[l][o] / batch;
                mb[l][o] = b1 * mb[l][o] + (1 - b1) * g;
                vb[l][o] = b2 * vb[l][o] + (1 - b2) * g * g;
                b[l][o] -= lr * (mb[l][o] / c1) / (Math.sqrt(vb[l][o] / c2) + 1e-8);
            }
        }
        zeroGrad();
    }
}
