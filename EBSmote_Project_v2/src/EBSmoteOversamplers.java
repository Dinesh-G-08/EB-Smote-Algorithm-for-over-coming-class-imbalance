import java.util.ArrayList;
import java.util.Collections;
import java.util.List;
import java.util.Random;
import java.util.concurrent.ForkJoinPool;

/**
 * EB-Smote (Algorithm 1 + Algorithm 2 of the paper, classes EBSmoteBorderSelector / EBSmoteGenerator)
 * packaged as an Oversampler, plus the ablation variants of Tables VI and VII:
 *
 *   ebsmote                 full method (Table VI/VII reference)
 *   ebsmote-select          "EB-Smote_-select": NO border selection - every training sample is used as seed,
 *                           Algorithm 2 is then applied unchanged
 *   ebsmote-generate        "EB-Smote_-generate": border samples are selected (Algorithm 1) but new samples are
 *                           made on line segments between border samples of the SAME class (Smote-like),
 *                           minority up to the ratio r and one new majority per border majority
 *   ebsmote-minority-only   "EB-Smote_-majority": only synthetic minority samples (no synthetic majority)
 *   ebsmote-majority-only   "EB-Smote_-minority": only synthetic majority samples (no synthetic minority)
 *
 * Parameter search (cfg.osGrid): off = use the command-line values; small = r{0.8,1,1.2},
 * Expand_alpha = Expand_beta in {0.2,0.5,0.8}, lambda {2,3}; paper = r{0.6..1.4}, both Expands 0.1..0.9, lambda {2,3,4}.
 */
final class EBSmoteOversamplers {

    private EBSmoteOversamplers() {
    }

    static Oversampler variant(String name) {
        return (x, y, seed, cfg) -> {
            Sets s = Sets.of(x, y);
            boolean select = name.equals("ebsmote-select");
            boolean generate = name.equals("ebsmote-generate");
            boolean minOnly = name.equals("ebsmote-minority-only");
            boolean majOnly = name.equals("ebsmote-majority-only");

            double[] rs, lambdas;
            double[][] expands; // pairs {expandA, expandB}
            switch (cfg.osGrid) {
                case "small":
                    rs = new double[] { 0.8, 1.0, 1.2 };
                    lambdas = new double[] { 2, 3 };
                    expands = new double[][] { { 0.2, 0.2 }, { 0.5, 0.5 }, { 0.8, 0.8 } };
                    break;
                case "paper":
                    rs = new double[] { 0.6, 0.8, 1.0, 1.2, 1.4 };
                    lambdas = new double[] { 2, 3, 4 };
                    expands = new double[81][];
                    int c = 0;
                    for (int a = 1; a <= 9; a++) for (int b = 1; b <= 9; b++) expands[c++] = new double[] { a / 10.0, b / 10.0 };
                    break;
                default:
                    rs = new double[] { cfg.gen.r };
                    lambdas = new double[] { cfg.lambda };
                    expands = new double[][] { { cfg.gen.expandA, cfg.gen.expandB } };
            }
            // parameters a variant does not use are not searched
            if (select) lambdas = new double[] { lambdas[0] };
            if (generate) expands = new double[][] { expands[0] };
            if (majOnly) {
                rs = new double[] { rs[0] };
                expands = new double[][] { { expands[0][0], expands[0][1] } };
            }
            if (minOnly) { // Expand_beta unused: keep one value per Expand_alpha
                List<double[]> uniq = new ArrayList<>();
                for (double[] e : expands) {
                    boolean dup = false;
                    for (double[] u : uniq) if (u[0] == e[0]) dup = true;
                    if (!dup) uniq.add(new double[] { e[0], e[0] });
                }
                expands = uniq.toArray(new double[0][]);
            }

            List<Cand> out = new ArrayList<>();
            for (double lambda : lambdas) {
                final EBSmoteBorderSelector.BorderSelectionResult border = select ? everything(s) : algorithm1(s, cfg, lambda);
                for (double r : rs)
                    for (double[] e : expands) {
                        final double rr = r, ea = e[0], eb = e[1], lam = lambda;
                        String desc = "lambda=" + lam + ";r=" + rr + ";expandA=" + ea + ";expandB=" + eb;
                        if (generate) desc = "lambda=" + lam + ";r=" + rr;
                        if (select) desc = "r=" + rr + ";expandA=" + ea + ";expandB=" + eb;
                        if (majOnly) desc = "lambda=" + lam + ";expandB=" + eb;
                        out.add(new Cand(desc, () -> {
                            if (generate) return withinClass(x, y, s, border, rr, seed);
                            return algorithm2(x, y, s, border, cfg, rr, ea, eb, !minOnly, !majOnly, seed);
                        }));
                    }
            }
            return out;
        };
    }

    private static EBSmoteBorderSelector.BorderSelectionResult algorithm1(Sets s, EBSmote.Config cfg, double lambda) {
        ForkJoinPool pool = new ForkJoinPool(1);
        try {
            int total = s.nMin + s.nMaj;
            int mA = Math.min(cfg.mAlpha, total - 1), mB = Math.min(cfg.mBeta, total - 1);
            return EBSmoteBorderSelector.selectBorderSamples(Arrays(s.min), Arrays(s.maj), mA, mB, lambda, pool);
        } finally {
            pool.shutdown();
        }
    }

    private static List<double[]> Arrays(double[][] a) {
        return java.util.Arrays.asList(a);
    }

    /** every sample counts as a seed (for the "-select" ablation) */
    private static EBSmoteBorderSelector.BorderSelectionResult everything(Sets s) {
        List<EBSmoteBorderSelector.Sample> mi = new ArrayList<>(), ma = new ArrayList<>();
        int idx = 0;
        for (double[] f : s.min) mi.add(new EBSmoteBorderSelector.Sample(f, 1, idx++));
        for (double[] f : s.maj) ma.add(new EBSmoteBorderSelector.Sample(f, 0, idx++));
        return new EBSmoteBorderSelector.BorderSelectionResult(mi, ma);
    }

    private static Resampled algorithm2(double[][] x, int[] y, Sets s,
            EBSmoteBorderSelector.BorderSelectionResult border, EBSmote.Config cfg, double r, double ea, double eb,
            boolean genMajority, boolean genMinority, long seed) {
        EBSmoteGenerator.Params p = new EBSmoteGenerator.Params();
        p.r = r;
        p.expandA = ea;
        p.expandB = eb;
        p.vA = cfg.gen.vA;
        p.wA = cfg.gen.wA;
        p.vB = cfg.gen.vB;
        p.wB = cfg.gen.wB;
        p.generateMajority = genMajority;
        p.generateMinority = genMinority;
        p.seed = seed;
        ForkJoinPool pool = new ForkJoinPool(1);
        try {
            EBSmoteGenerator.GenerationResult g = EBSmoteGenerator.generate(
                    border.borderMinority, border.borderMajority, s.nMin, s.nMaj, p, pool);
            return Resampled.add(x, y, g.newMinority, g.newMajority);
        } finally {
            pool.shutdown();
        }
    }

    /** "-generate" ablation: Smote-like generation inside the border minority / border majority sets. */
    private static Resampled withinClass(double[][] x, int[] y, Sets s,
            EBSmoteBorderSelector.BorderSelectionResult border, double r, long seed) {
        List<double[]> bMin = new ArrayList<>(), bMaj = new ArrayList<>();
        for (EBSmoteBorderSelector.Sample q : border.borderMinority) bMin.add(q.features);
        for (EBSmoteBorderSelector.Sample q : border.borderMajority) bMaj.add(q.features);
        if (bMin.isEmpty() || bMaj.isEmpty())
            return Resampled.add(x, y, Collections.<double[]>emptyList(), Collections.<double[]>emptyList());
        Random rnd = new Random(seed);
        double[][] mi = bMin.toArray(new double[0][]), ma = bMaj.toArray(new double[0][]);
        int[][] nnMin = Knn.query(mi, mi, 5, Sets.identity(mi.length));
        int[][] nnMaj = Knn.query(ma, ma, 5, Sets.identity(ma.length));
        List<double[]> newMaj = new ArrayList<>();
        for (int i = 0; i < ma.length; i++) newMaj.add(interp(ma[i], ma, nnMaj[i], rnd));
        int majAfter = s.nMaj + newMaj.size();
        int need = (int) Math.max(0, Math.round(r * majAfter) - s.nMin);
        List<double[]> newMin = new ArrayList<>();
        for (int t = 0; t < need; t++) {
            int i = rnd.nextInt(mi.length);
            newMin.add(interp(mi[i], mi, nnMin[i], rnd));
        }
        return Resampled.add(x, y, newMin, newMaj);
    }

    private static double[] interp(double[] a, double[][] set, int[] nn, Random rnd) {
        if (nn.length == 0) return a.clone();
        double[] b = set[nn[rnd.nextInt(nn.length)]];
        double u = rnd.nextDouble();
        double[] o = new double[a.length];
        for (int i = 0; i < o.length; i++) o[i] = a[i] + u * (b[i] - a[i]);
        return o;
    }
}
