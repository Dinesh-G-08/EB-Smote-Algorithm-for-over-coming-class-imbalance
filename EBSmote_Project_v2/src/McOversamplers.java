import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.List;
import java.util.concurrent.ForkJoinPool;
import java.util.function.Supplier;

/** One parameter setting of a multiclass oversampler; make() returns the resampled multiclass training set. */
final class McCand {
    final String desc;
    final Supplier<McResampled> make;

    McCand(String desc, Supplier<McResampled> make) {
        this.desc = desc;
        this.make = make;
    }
}

interface McOversampler {
    List<McCand> candidates(double[][] x, int[] y, int k, long seed, EBSmote.Config cfg);
}

/**
 * Oversamplers for K > 2 classes.
 *
 *   none               no sampling
 *   ros, smote, adasyn, borderline1, borderline2, svmsmote
 *                      the binary comparison methods of the paper applied ONE-VS-REST: every class except the
 *                      largest is treated once as "minority" (all other classes = "majority") and receives new
 *                      samples until it reaches round(r * size of the largest class)
 *   ebsmote-ovr        the BINARY EB-Smote (Algorithms 1+2 of the paper) applied one-vs-rest in the same way
 *                      (no synthetic samples of the "rest"); shows what the unified multiclass design adds
 *   mc-ebsmote         MC-EB-SMOTE, the proposed multiclass method (EBSmoteMulticlass)
 *   mc-ebsmote-minority-only   MC-EB-SMOTE without synthetic samples of the largest class (ablation)
 *   mc-ebsmote-select          MC-EB-SMOTE without border selection: every sample is a seed (ablation)
 *
 * Parameter search (cfg.osGrid): ratio r relative to the largest class from {cfg.r} (off), {0.8,1,1.2} (small) or
 * {0.6..1.4} (paper); the EB variants additionally search lambda and Expand exactly like the binary method.
 * TVAE / CTGAN are not part of the multiclass suite.
 */
final class McOversamplers {

    static final List<String> MAIN = Collections.unmodifiableList(Arrays.asList("none", "ros", "smote", "adasyn",
            "borderline1", "borderline2", "svmsmote", "ebsmote-ovr", "mc-ebsmote"));
    static final List<String> ABLATION = Collections.unmodifiableList(Arrays.asList("mc-ebsmote-select",
            "mc-ebsmote-minority-only", "mc-ebsmote"));

    private McOversamplers() {
    }

    static List<String> all() {
        List<String> l = new ArrayList<>(MAIN);
        for (String m : ABLATION) if (!l.contains(m)) l.add(m);
        return l;
    }

    static boolean known(String m) {
        return all().contains(m);
    }

    static McOversampler get(String name) {
        switch (name) {
            case "none":
                return (x, y, k, seed, cfg) -> Collections.singletonList(new McCand("none", () -> McResampled.none(x, y, k)));
            case "ros":
            case "smote":
            case "adasyn":
            case "borderline1":
            case "borderline2":
            case "svmsmote":
                return ovrBaseline(name);
            case "ebsmote-ovr":
                return ebsmoteOvr();
            case "mc-ebsmote":
            case "mc-ebsmote-minority-only":
            case "mc-ebsmote-select":
                return mcEbsmote(name);
            default:
                throw new IllegalArgumentException("unknown multiclass method '" + name + "'");
        }
    }

    // ---------------------------------------------------------------- grids

    static double[] rGrid(EBSmote.Config cfg) {
        switch (cfg.osGrid) {
            case "small": return new double[] { 0.8, 1.0, 1.2 };
            case "paper": return new double[] { 0.6, 0.8, 1.0, 1.2, 1.4 };
            default: return new double[] { cfg.gen.r };
        }
    }

    private static double[] lambdaGrid(EBSmote.Config cfg) {
        switch (cfg.osGrid) {
            case "small": return new double[] { 2, 3 };
            case "paper": return new double[] { 2, 3, 4 };
            default: return new double[] { cfg.lambda };
        }
    }

    private static double[][] expandGrid(EBSmote.Config cfg) {
        switch (cfg.osGrid) {
            case "small": return new double[][] { { 0.2, 0.2 }, { 0.5, 0.5 }, { 0.8, 0.8 } };
            case "paper": {
                double[][] e = new double[81][];
                int c = 0;
                for (int a = 1; a <= 9; a++) for (int b = 1; b <= 9; b++) e[c++] = new double[] { a / 10.0, b / 10.0 };
                return e;
            }
            default: return new double[][] { { cfg.gen.expandA, cfg.gen.expandB } };
        }
    }

    // ---------------------------------------------------------------- helpers

    private static int[] sizes(int[] y, int k) {
        int[] s = new int[k];
        for (int c : y) s[c]++;
        return s;
    }

    private static int largest(int[] size) {
        int m = 0;
        for (int c = 1; c < size.length; c++) if (size[c] > size[m]) m = c;
        return m;
    }

    /** config for the binary oversamplers: no internal search, ratio r */
    private static EBSmote.Config binaryConfig(EBSmote.Config cfg, double r) {
        EBSmote.Config b = new EBSmote.Config();
        b.mAlpha = cfg.mAlpha;
        b.mBeta = cfg.mBeta;
        b.lambda = cfg.lambda;
        b.osGrid = "off";
        b.genSteps = cfg.genSteps;
        b.gen.r = r;
        b.gen.vA = cfg.gen.vA;
        b.gen.wA = cfg.gen.wA;
        b.gen.vB = cfg.gen.vB;
        b.gen.wB = cfg.gen.wB;
        return b;
    }

    // ---------------------------------------------------------------- one-vs-rest baselines

    private static McOversampler ovrBaseline(String name) {
        return (x, y, k, seed, cfg) -> {
            List<McCand> out = new ArrayList<>();
            for (double r : rGrid(cfg)) {
                final double rr = r;
                out.add(new McCand("r=" + rr, () -> {
                    int n = x.length;
                    int[] size = sizes(y, k);
                    long target = Math.round(rr * size[largest(size)]);
                    List<double[]> nx = new ArrayList<>();
                    List<Integer> ny = new ArrayList<>();
                    for (int c = 0; c < k; c++) {
                        if (size[c] >= target) continue;
                        int[] yb = new int[n];
                        for (int i = 0; i < n; i++) yb[i] = y[i] == c ? 1 : 0;
                        double rBin = (double) target / (n - size[c]);
                        Oversampler o = Oversamplers.get(name);
                        Resampled rs = o.candidates(x, yb, seed + 101L * c, binaryConfig(cfg, rBin)).get(0).make.get();
                        for (int i = n; i < n + rs.synMin; i++) { // rows after the originals: new minority first
                            nx.add(rs.x[i]);
                            ny.add(c);
                        }
                    }
                    return McResampled.add(x, y, nx, ny, k);
                }));
            }
            return out;
        };
    }

    // ---------------------------------------------------------------- binary EB-Smote, one-vs-rest

    private static McOversampler ebsmoteOvr() {
        return (x, y, k, seed, cfg) -> {
            List<McCand> out = new ArrayList<>();
            int n = x.length;
            int[] size = sizes(y, k);
            int major = largest(size);
            for (double lambda : lambdaGrid(cfg)) {
                // Algorithm 1 of the binary method for every class "c versus rest"
                final EBSmoteBorderSelector.BorderSelectionResult[] border = new EBSmoteBorderSelector.BorderSelectionResult[k];
                for (int c = 0; c < k; c++) {
                    if (c == major || size[c] < 1) continue;
                    List<double[]> mi = new ArrayList<>(), ma = new ArrayList<>();
                    for (int i = 0; i < n; i++) (y[i] == c ? mi : ma).add(x[i]);
                    int mA = Math.min(cfg.mAlpha, n - 1), mB = Math.min(cfg.mBeta, n - 1);
                    ForkJoinPool pool = new ForkJoinPool(1);
                    try {
                        border[c] = EBSmoteBorderSelector.selectBorderSamples(mi, ma, mA, mB, lambda, pool);
                    } finally {
                        pool.shutdown();
                    }
                }
                for (double r : rGrid(cfg))
                    for (double[] e : expandGrid(cfg)) {
                        final double rr = r, ea = e[0], lam = lambda;
                        out.add(new McCand("lambda=" + lam + ";r=" + rr + ";expand=" + ea, () -> {
                            long target = Math.round(rr * size[major]);
                            List<double[]> nx = new ArrayList<>();
                            List<Integer> ny = new ArrayList<>();
                            for (int c = 0; c < k; c++) {
                                if (c == major || size[c] >= target || border[c] == null) continue;
                                EBSmoteGenerator.Params p = new EBSmoteGenerator.Params();
                                p.r = (double) target / (n - size[c]);
                                p.expandA = ea;
                                p.expandB = ea;
                                p.vA = cfg.gen.vA;
                                p.wA = cfg.gen.wA;
                                p.vB = cfg.gen.vB;
                                p.wB = cfg.gen.wB;
                                p.generateMajority = false;
                                p.seed = seed + 101L * c;
                                ForkJoinPool pool = new ForkJoinPool(1);
                                try {
                                    EBSmoteGenerator.GenerationResult g = EBSmoteGenerator.generate(border[c].borderMinority,
                                            border[c].borderMajority, size[c], n - size[c], p, pool);
                                    for (double[] f : g.newMinority) {
                                        nx.add(f);
                                        ny.add(c);
                                    }
                                } finally {
                                    pool.shutdown();
                                }
                            }
                            return McResampled.add(x, y, nx, ny, k);
                        }));
                    }
            }
            return out;
        };
    }

    // ---------------------------------------------------------------- MC-EB-SMOTE (proposed)

    private static McOversampler mcEbsmote(String name) {
        final boolean minOnly = name.equals("mc-ebsmote-minority-only");
        final boolean select = name.equals("mc-ebsmote-select");
        return (x, y, k, seed, cfg) -> {
            List<McCand> out = new ArrayList<>();
            double[] lambdas = lambdaGrid(cfg);
            if (select) lambdas = new double[] { lambdas[0] };
            for (double lambda : lambdas) {
                final EBSmoteMulticlass.Border border = EBSmoteMulticlass.select(x, y, k, Math.min(cfg.mAlpha, x.length - 1),
                        lambda, !select);
                java.util.Set<String> seen = new java.util.HashSet<>();
                for (double r : rGrid(cfg))
                    for (double[] e : expandGrid(cfg)) {
                        final double rr = r, ea = e[0], eb = e[1], lam = lambda;
                        String desc = "lambda=" + lam + ";r=" + rr + ";expandMinor=" + ea + ";expandMajor=" + eb;
                        if (select) desc = "r=" + rr + ";expandMinor=" + ea + ";expandMajor=" + eb;
                        if (minOnly && !seen.add(rr + "|" + ea)) continue; // Expand of the largest class is unused
                        out.add(new McCand(desc, () -> {
                            EBSmoteMulticlass.Params p = new EBSmoteMulticlass.Params();
                            p.m = cfg.mAlpha;
                            p.lambda = lam;
                            p.r = rr;
                            p.expandMinor = ea;
                            p.expandMajor = eb;
                            p.v = cfg.gen.vA;
                            p.w = cfg.gen.wA;
                            p.generateMajor = !minOnly;
                            p.selectBorder = !select;
                            p.seed = seed;
                            EBSmoteMulticlass.Generated g = EBSmoteMulticlass.generate(x, y, k, border, p);
                            return McResampled.add(x, y, g.x, g.y, k);
                        }));
                    }
            }
            return out;
        };
    }
}
