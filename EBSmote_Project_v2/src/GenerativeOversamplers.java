import java.util.ArrayList;
import java.util.Collections;
import java.util.List;
import java.util.Random;

/**
 * Deep generative oversamplers used as comparison methods in the paper: TVAE and CTGAN
 * (Xu et al., "Modeling tabular data using conditional GAN").
 *
 * IMPORTANT - these are compact pure-Java re-implementations for NUMERIC data, not the original
 * Python packages:
 *   TVAE : variational auto-encoder (2 x 64 hidden units, latent size <= 16) trained on the minority
 *          samples only, squared-error reconstruction + 0.1 * KL, Adam 1e-3.
 *   CTGAN: generator (noise 16 -> 64 -> 64 -> d) and discriminator (d -> 64 -> 64 -> 1) trained on the
 *          minority samples only with the non-saturating GAN loss, Adam 2e-4 (beta1 0.5). The
 *          mode-specific normalisation and the conditional vector of the original are not used
 *          (with a single class and numeric features they add little); the original uses WGAN-GP.
 * Training length is --gen-steps mini-batches of 32. The model is trained once per training set and
 * can then produce any number of samples, so the ratio r is searched without re-training.
 * Minority data are standardised with their own mean/std before training and mapped back after sampling.
 */
final class GenerativeOversamplers {

    private static final int H = 64, BATCH = 32;

    private GenerativeOversamplers() {
    }

    private interface Sampler {
        double[] sample(Random rnd); // in standardised space
    }

    private interface Trainer {
        Sampler train(double[][] data, Random rnd, int steps);
    }

    static Oversampler tvae() {
        return make(GenerativeOversamplers::trainVae);
    }

    static Oversampler ctgan() {
        return make(GenerativeOversamplers::trainGan);
    }

    private static Oversampler make(Trainer trainer) {
        return (x, y, seed, cfg) -> {
            Sets s = Sets.of(x, y);
            int d = x[0].length;
            double[] mean = new double[d], sd = new double[d];
            for (double[] r : s.min) for (int f = 0; f < d; f++) mean[f] += r[f] / s.nMin;
            for (double[] r : s.min) for (int f = 0; f < d; f++) sd[f] += (r[f] - mean[f]) * (r[f] - mean[f]) / s.nMin;
            for (int f = 0; f < d; f++) {
                sd[f] = Math.sqrt(sd[f]);
                if (sd[f] < 1e-9) sd[f] = 1;
            }
            double[][] z = new double[s.nMin][d];
            for (int i = 0; i < s.nMin; i++) for (int f = 0; f < d; f++) z[i][f] = (s.min[i][f] - mean[f]) / sd[f];

            Random rnd = new Random(seed);
            Sampler sampler = s.nMin >= 4 ? trainer.train(z, rnd, cfg.genSteps) : null;

            List<Cand> out = new ArrayList<>();
            for (double r : Oversamplers.rGrid(cfg)) {
                final int need = Oversamplers.need(r, s.nMin, s.nMaj);
                out.add(new Cand("r=" + r, () -> {
                    Random g = new Random(seed + 99);
                    List<double[]> list = new ArrayList<>();
                    for (int t = 0; t < need; t++) {
                        if (sampler == null) {
                            list.add(s.min[g.nextInt(s.nMin)].clone()); // too few minority samples to train
                            continue;
                        }
                        double[] v = sampler.sample(g);
                        double[] o = new double[d];
                        for (int f = 0; f < d; f++) o[f] = v[f] * sd[f] + mean[f];
                        list.add(o);
                    }
                    return Resampled.add(x, y, list, Collections.<double[]>emptyList());
                }));
            }
            return out;
        };
    }

    // ---------------------------------------------------------------- TVAE

    private static Sampler trainVae(double[][] data, Random rnd, int steps) {
        int n = data.length, d = data[0].length;
        int L = Math.max(2, Math.min(16, d));
        Net enc = new Net(new int[] { d, H, H, 2 * L }, rnd);
        Net dec = new Net(new int[] { L, H, H, d }, rnd);
        final double klw = 0.1;
        for (int step = 0; step < steps; step++) {
            for (int b = 0; b < BATCH; b++) {
                double[] xi = data[rnd.nextInt(n)];
                double[] o = enc.forward(xi);
                double[] z = new double[L], eps = new double[L], lv = new double[L];
                for (int k = 0; k < L; k++) {
                    lv[k] = Math.max(-10, Math.min(10, o[L + k]));
                    eps[k] = rnd.nextGaussian();
                    z[k] = o[k] + Math.exp(0.5 * lv[k]) * eps[k];
                }
                double[] xh = dec.forward(z);
                double[] gx = new double[d];
                for (int f = 0; f < d; f++) gx[f] = xh[f] - xi[f]; // grad of 0.5 * squared error
                double[] gz = dec.backward(gx);
                double[] ge = new double[2 * L];
                for (int k = 0; k < L; k++) {
                    ge[k] = gz[k] + klw * o[k];
                    ge[L + k] = gz[k] * eps[k] * 0.5 * Math.exp(0.5 * lv[k]) + klw * 0.5 * (Math.exp(lv[k]) - 1);
                }
                enc.backward(ge);
            }
            enc.step(1e-3, 0.9, 0.999, BATCH);
            dec.step(1e-3, 0.9, 0.999, BATCH);
        }
        return g -> {
            double[] z = new double[L];
            for (int k = 0; k < L; k++) z[k] = g.nextGaussian();
            return dec.forward(z);
        };
    }

    // ---------------------------------------------------------------- CTGAN (simplified GAN)

    private static Sampler trainGan(double[][] data, Random rnd, int steps) {
        int n = data.length, d = data[0].length;
        final int Z = 16;
        Net gen = new Net(new int[] { Z, H, H, d }, rnd);
        Net dis = new Net(new int[] { d, H, H, 1 }, rnd);
        for (int step = 0; step < steps; step++) {
            // ---- discriminator: real -> 0.9 (label smoothing), fake -> 0
            for (int b = 0; b < BATCH; b++) {
                double[] real = data[rnd.nextInt(n)];
                double p = sigmoid(dis.forward(real)[0]);
                dis.backward(new double[] { p - 0.9 });
                double[] noise = noise(Z, rnd);
                double[] fake = gen.forward(noise);
                double pf = sigmoid(dis.forward(fake)[0]);
                dis.backward(new double[] { pf });
            }
            dis.step(2e-4, 0.5, 0.999, BATCH);
            // ---- generator: make the discriminator say "real" (non-saturating loss)
            for (int b = 0; b < BATCH; b++) {
                double[] fake = gen.forward(noise(Z, rnd));
                double pf = sigmoid(dis.forward(fake)[0]);
                double[] gIn = dis.backward(new double[] { pf - 1.0 });
                gen.backward(gIn);
            }
            dis.zeroGrad(); // discriminator weights are not updated in the generator step
            gen.step(2e-4, 0.5, 0.999, BATCH);
        }
        return g -> gen.forward(noise(Z, g));
    }

    private static double[] noise(int z, Random rnd) {
        double[] v = new double[z];
        for (int i = 0; i < z; i++) v[i] = rnd.nextGaussian();
        return v;
    }

    private static double sigmoid(double v) {
        return 1.0 / (1.0 + Math.exp(-v));
    }
}
