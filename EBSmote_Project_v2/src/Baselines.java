import java.util.ArrayList;
import java.util.Collections;
import java.util.List;
import java.util.Random;

/**
 * The comparison methods of the paper: no sampling, random over-sampling, Smote, Adasyn,
 * Borderline-Smote1/2 and SVM-Smote. All use 5 nearest neighbours (as in the paper, Sec. IV-B)
 * and a searched ratio r (minority:majority after resampling).
 *
 * Fallbacks where the original method would fail: if there are no "danger" samples
 * (Borderline / SVM-Smote) plain Smote over all minority samples is used; with fewer than
 * 2 minority samples Smote duplicates samples.
 */
final class Baselines {

    static final int K = 5;

    private Baselines() {
    }

    private interface Gen {
        Resampled make(int need, Random rnd);
    }

    private static List<Cand> perR(double[][] x, int[] y, long seed, EBSmote.Config cfg, Sets s, Gen g) {
        List<Cand> out = new ArrayList<>();
        for (double r : Oversamplers.rGrid(cfg)) {
            final int need = Oversamplers.need(r, s.nMin, s.nMaj);
            out.add(new Cand("r=" + r, () -> g.make(need, new Random(seed))));
        }
        return out;
    }

    private static double[] lerp(double[] a, double[] b, double t) {
        double[] r = new double[a.length];
        for (int i = 0; i < r.length; i++) r[i] = a[i] + t * (b[i] - a[i]);
        return r;
    }

    private static Resampled addMin(double[][] x, int[] y, List<double[]> g) {
        return Resampled.add(x, y, g, Collections.<double[]>emptyList());
    }

    // ---------------------------------------------------------------

    static Oversampler none() {
        return (x, y, seed, cfg) -> Collections.singletonList(new Cand("none", () -> Resampled.none(x, y)));
    }

    /** Random over-sampling: duplicate randomly chosen minority samples. */
    static Oversampler ros() {
        return (x, y, seed, cfg) -> {
            Sets s = Sets.of(x, y);
            return perR(x, y, seed, cfg, s, (need, rnd) -> {
                List<double[]> g = new ArrayList<>();
                for (int t = 0; t < need; t++) g.add(s.min[rnd.nextInt(s.nMin)].clone());
                return addMin(x, y, g);
            });
        };
    }

    /** Smote: x + u * (neighbour - x), neighbour among the 5 nearest minority samples. */
    static Oversampler smote() {
        return (x, y, seed, cfg) -> {
            Sets s = Sets.of(x, y);
            int[][] nn = s.nMin >= 2 ? Knn.query(s.min, s.min, K, Sets.identity(s.nMin)) : null;
            return perR(x, y, seed, cfg, s, (need, rnd) -> addMin(x, y, plainSmote(s, nn, need, rnd)));
        };
    }

    private static List<double[]> plainSmote(Sets s, int[][] nn, int need, Random rnd) {
        List<double[]> g = new ArrayList<>();
        for (int t = 0; t < need; t++) {
            int i = rnd.nextInt(s.nMin);
            if (nn == null || nn[i].length == 0) g.add(s.min[i].clone());
            else g.add(lerp(s.min[i], s.min[nn[i][rnd.nextInt(nn[i].length)]], rnd.nextDouble()));
        }
        return g;
    }

    /** Adasyn: more synthetic samples for minority samples with more majority neighbours (K=5, whole set). */
    static Oversampler adasyn() {
        return (x, y, seed, cfg) -> {
            Sets s = Sets.of(x, y);
            int[][] nnMin = s.nMin >= 2 ? Knn.query(s.min, s.min, K, Sets.identity(s.nMin)) : null;
            int[][] nnAll = Knn.query(s.min, x, K, s.minIdx);
            double[] ratio = new double[s.nMin];
            double sum = 0;
            for (int i = 0; i < s.nMin; i++) {
                int maj = 0;
                for (int j : nnAll[i]) if (y[j] == 0) maj++;
                ratio[i] = nnAll[i].length == 0 ? 0 : (double) maj / nnAll[i].length;
                sum += ratio[i];
            }
            if (sum == 0) {
                java.util.Arrays.fill(ratio, 1.0);
                sum = s.nMin;
            }
            final double total = sum;
            return perR(x, y, seed, cfg, s, (need, rnd) -> {
                List<double[]> g = new ArrayList<>();
                for (int i = 0; i < s.nMin; i++) {
                    int gi = (int) Math.round(ratio[i] / total * need);
                    for (int t = 0; t < gi; t++) {
                        if (nnMin == null || nnMin[i].length == 0) g.add(s.min[i].clone());
                        else g.add(lerp(s.min[i], s.min[nnMin[i][rnd.nextInt(nnMin[i].length)]], rnd.nextDouble()));
                    }
                }
                return addMin(x, y, g);
            });
        };
    }

    /**
     * Borderline-Smote. "danger" = minority samples whose 5 nearest neighbours (whole set) contain
     * m/2 <= majority < m. Version 1 interpolates towards a minority neighbour (gap 0..1); version 2
     * picks a neighbour from the whole set and uses gap 0..1 for a minority and 0..0.5 for a majority neighbour.
     */
    static Oversampler borderline(boolean version2) {
        return (x, y, seed, cfg) -> {
            Sets s = Sets.of(x, y);
            int[][] nnAll = Knn.query(s.min, x, K, s.minIdx);
            List<Integer> danger = new ArrayList<>();
            for (int i = 0; i < s.nMin; i++) {
                int m = nnAll[i].length, maj = 0;
                for (int j : nnAll[i]) if (y[j] == 0) maj++;
                if (m > 0 && maj >= m / 2.0 && maj < m) danger.add(i);
            }
            int[][] nnMin = s.nMin >= 2 ? Knn.query(s.min, s.min, K, Sets.identity(s.nMin)) : null;
            return perR(x, y, seed, cfg, s, (need, rnd) -> {
                if (danger.isEmpty()) return addMin(x, y, plainSmote(s, nnMin, need, rnd));
                List<double[]> g = new ArrayList<>();
                for (int t = 0; t < need; t++) {
                    int i = danger.get(rnd.nextInt(danger.size()));
                    if (!version2) {
                        if (nnMin == null || nnMin[i].length == 0) g.add(s.min[i].clone());
                        else g.add(lerp(s.min[i], s.min[nnMin[i][rnd.nextInt(nnMin[i].length)]], rnd.nextDouble()));
                    } else {
                        int j = nnAll[i][rnd.nextInt(nnAll[i].length)];
                        double gap = rnd.nextDouble() * (y[j] == 1 ? 1.0 : 0.5);
                        g.add(lerp(s.min[i], x[j], gap));
                    }
                }
                return addMin(x, y, g);
            });
        };
    }

    /**
     * SVM-Smote: an SVM (RBF, C=1) is trained; the minority support vectors are the seeds. Seeds with
     * mostly majority neighbours are "danger" (interpolate towards a minority neighbour), the others
     * are "safe" (extrapolate away from it by up to 0.5 of the distance). Pure-noise seeds are ignored.
     */
    static Oversampler svmSmote() {
        return (x, y, seed, cfg) -> {
            Sets s = Sets.of(x, y);
            int[][] nnMin = s.nMin >= 2 ? Knn.query(s.min, s.min, K, Sets.identity(s.nMin)) : null;
            // support vectors among the minority class
            int[] pos = new int[x.length];
            java.util.Arrays.fill(pos, -1);
            for (int i = 0; i < s.nMin; i++) pos[s.minIdx[i]] = i;
            SvmModel svm = new SvmModel(1.0, SvmModel.Kernel.RBF);
            svm.fit(x, y);
            List<Integer> danger = new ArrayList<>(), safe = new ArrayList<>();
            List<Integer> seeds = new ArrayList<>();
            for (int idx : svm.supportIndices()) if (pos[idx] >= 0) seeds.add(pos[idx]);
            if (!seeds.isEmpty()) {
                double[][] q = new double[seeds.size()][];
                int[] self = new int[seeds.size()];
                for (int a = 0; a < q.length; a++) {
                    q[a] = s.min[seeds.get(a)];
                    self[a] = s.minIdx[seeds.get(a)];
                }
                int[][] nn = Knn.query(q, x, K, self);
                for (int a = 0; a < q.length; a++) {
                    int m = nn[a].length, maj = 0;
                    for (int j : nn[a]) if (y[j] == 0) maj++;
                    if (m == 0) continue;
                    if (maj == m) continue; // noise
                    if (maj >= m / 2.0) danger.add(seeds.get(a)); else safe.add(seeds.get(a));
                }
            }
            return perR(x, y, seed, cfg, s, (need, rnd) -> {
                if (danger.isEmpty() && safe.isEmpty()) return addMin(x, y, plainSmote(s, nnMin, need, rnd));
                int nDanger = (int) (need * ((double) danger.size() / (danger.size() + safe.size())));
                List<double[]> g = new ArrayList<>();
                for (int t = 0; t < need; t++) {
                    boolean dg = t < nDanger;
                    List<Integer> pool = dg ? danger : safe;
                    if (pool.isEmpty()) pool = dg ? safe : danger;
                    int i = pool.get(rnd.nextInt(pool.size()));
                    if (nnMin == null || nnMin[i].length == 0) {
                        g.add(s.min[i].clone());
                        continue;
                    }
                    double[] nb = s.min[nnMin[i][rnd.nextInt(nnMin[i].length)]];
                    double step = dg ? rnd.nextDouble() : -0.5 * rnd.nextDouble();
                    g.add(lerp(s.min[i], nb, step));
                }
                return addMin(x, y, g);
            });
        };
    }
}
