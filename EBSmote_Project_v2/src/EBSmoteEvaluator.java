import java.io.BufferedWriter;
import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardOpenOption;
import java.util.ArrayList;
import java.util.Collections;
import java.util.HashSet;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Random;
import java.util.Set;
import java.util.concurrent.Callable;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.Future;
import java.util.function.Supplier;

public class EBSmoteEvaluator {

    static final String[] METRICS = { "TypeI", "TypeII", "Precision", "AUPRC", "AUROC" };
    static final String DETAILED = "all_datasets_detailed.csv";
    static final String DESCRIPTION = "table_III_dataset_description.csv";
    static final String DETAILED_HEADER = "dataset,method,classifier,split,os_seed,train_minority,train_majority,"
            + "synthetic_minority,synthetic_majority,TypeI_pct,TypeII_pct,Precision_pct,AUPRC_pct,AUROC_pct,"
            + "oversampler_params,classifier_params";

    static class Row {
        String dataset, method, classifier, osParams = "", clfParams = "";
        int split, osSeed, trainMin, trainMaj, synMin, synMaj;
        double[] m = new double[METRICS.length]; // percent
    }

    private static class Split {
        double[][] trX, teX;
        int[] trY, teY;
    }

    private static class Data {
        double[][] x;
        int[] y; // 1 = minority
        String minLabel;
        boolean auto;
    }

    static void run(EBSmote.Config cfg, List<EBSmote.Job> jobs) throws IOException {
        Files.createDirectories(cfg.outDir);
        Path detailed = cfg.outDir.resolve(DETAILED);
        Path desc = cfg.outDir.resolve(DESCRIPTION);

        if (cfg.reportOnly) {
            Reports.generate(cfg);
            return;
        }

        System.out.println("EVALUATION | profile=" + cfg.profile + " methods=" + cfg.methods);
        System.out.println("  classifiers=" + cfg.classifiers + " splits=" + cfg.splits + " os-seeds=" + cfg.osSeeds
                + " test=" + cfg.testSize + " clf-tuning=" + (cfg.tune ? "on (cv=" + cfg.cvFolds + ")" : "off")
                + " os-grid=" + cfg.osGrid + (cfg.osGrid.equals("off") ? "" : " (cv=" + cfg.osCvFolds + ", proxy=" + cfg.osTuneClf + ")")
                + " scale=" + cfg.scale + " max-samples=" + (cfg.maxSamples > 0 ? cfg.maxSamples : "all"));
        System.out.println("  EB-Smote: alpha=" + cfg.mAlpha + " beta=" + cfg.mBeta + " lambda=" + cfg.lambda
                + " r=" + cfg.gen.r + " expandA=" + cfg.gen.expandA + " expandB=" + cfg.gen.expandB
                + (cfg.osGrid.equals("off") ? "" : "  (these are replaced by the searched values)"));

        Set<String> done = new HashSet<>();
        if (cfg.resume && Files.exists(detailed)) {
            done = Reports.datasetsIn(detailed);
            System.out.println("  --resume: " + done.size() + " dataset(s) already in " + DETAILED + ": " + done);
        } else {
            write(detailed, DETAILED_HEADER + "\n", false);
            write(desc, "dataset,features,samples,majority,minority,imbalance_ratio\n", false);
        }

        ExecutorService ex = Executors.newFixedThreadPool(cfg.threads);
        long t0 = System.currentTimeMillis();
        int k = 0, ok = 0, failed = 0;
        for (EBSmote.Job job : jobs) {
            k++;
            String name = job.file.getFileName().toString().replaceAll("\\.[^.]*$", "");
            System.out.println("\n[" + k + "/" + jobs.size() + "] " + job.file);
            if (done.contains(name)) {
                System.out.println("  already done, skipped (--resume)");
                continue;
            }
            long s = System.currentTimeMillis();
            try {
                List<Row> rows = evalDataset(job, name, cfg, ex, desc);
                StringBuilder sb = new StringBuilder();
                for (Row r : rows) sb.append(format(r)).append("\n");
                write(detailed, sb.toString(), true); // checkpoint
                printDataset(rows);
                ok++;
                System.out.println("  Done in " + (System.currentTimeMillis() - s) / 1000.0 + " s");
            } catch (Exception e) {
                failed++;
                System.err.println("  FAILED: " + e);
            }
        }
        ex.shutdown();
        System.out.println("\nDatasets finished: " + ok + " ok, " + failed + " failed, "
                + (System.currentTimeMillis() - t0) / 1000.0 + " s");
        Reports.generate(cfg);
    }

    private static void write(Path p, String text, boolean append) throws IOException {
        if (append)
            Files.write(p, text.getBytes(StandardCharsets.UTF_8), StandardOpenOption.CREATE, StandardOpenOption.APPEND);
        else
            Files.write(p, text.getBytes(StandardCharsets.UTF_8));
    }

    static String format(Row r) {
        return String.format(Locale.ROOT, "%s,%s,%s,%d,%d,%d,%d,%d,%d,%.4f,%.4f,%.4f,%.4f,%.4f,%s,%s", r.dataset,
                r.method, r.classifier, r.split, r.osSeed, r.trainMin, r.trainMaj, r.synMin, r.synMaj, r.m[0], r.m[1],
                r.m[2], r.m[3], r.m[4], r.osParams.replace(',', ' '), r.clfParams.replace(',', ' '));
    }

 

    private static List<Row> evalDataset(EBSmote.Job job, String name, EBSmote.Config cfg, ExecutorService ex,
            Path descFile) throws Exception {
        Data d = load(job, cfg);
        if (cfg.maxSamples > 0 && d.y.length > cfg.maxSamples) d = subsample(d, cfg.maxSamples, cfg.gen.seed);
        int pos = 0;
        for (int v : d.y) pos += v;
        int neg = d.y.length - pos;
        System.out.println("  Loaded " + pos + " minority (label '" + d.minLabel + (d.auto ? "', auto-detected" : "'")
                + ") and " + neg + " majority samples, " + d.x[0].length + " features.");
        write(descFile, String.format(Locale.ROOT, "%s,%d,%d,%d,%d,%.2f%n", name, d.x[0].length, d.y.length, neg, pos,
                (double) neg / pos), true);

        List<Future<List<Row>>> futures = new ArrayList<>();
        for (int s = 0; s < cfg.splits; s++) {
            final Split sp = makeSplit(d, cfg, s);
            for (String method : cfg.methods) {
                int seeds = method.equals("none") ? 1 : cfg.osSeeds; // no randomness without oversampling
                for (int o = 0; o < seeds; o++) {
                    final int split = s, os = o;
                    final String m = method;
                    futures.add(ex.submit((Callable<List<Row>>) () -> runTask(name, m, split, os, sp, cfg)));
                }
            }
        }
        List<Row> rows = new ArrayList<>();
        long t0 = System.currentTimeMillis();
        int n = 0;
        for (Future<List<Row>> f : futures) {
            rows.addAll(f.get());
            n++;
            System.out.printf(Locale.ROOT, "  progress: %d/%d tasks (%.1f min elapsed)%n", n, futures.size(),
                    (System.currentTimeMillis() - t0) / 60000.0);
        }
        return rows;
    }

    private static List<Row> runTask(String name, String method, int split, int osSeed, Split sp, EBSmote.Config cfg) {
        long seed = cfg.gen.seed + 7919L * split + 31L * osSeed;

        // ---- oversampling (parameters chosen by cross-validation on the training set) ----
        Oversampler os = Oversamplers.get(method);
        List<Cand> cands = os.candidates(sp.trX, sp.trY, seed, cfg);
        int best = 0;
        if (cands.size() > 1) best = tuneOversampler(os, sp, seed, cfg, cands.size());
        Resampled res = cands.get(best).make.get();
        String osDesc = cands.get(best).desc;

        double[][] x = res.x;
        int[] y = res.y;
        int trMin = 0;
        for (int v : y) trMin += v;
        int[] fold = cfg.tune ? stratifiedFolds(y, cfg.cvFolds, seed) : null;

        List<Row> rows = new ArrayList<>();
        for (String clf : cfg.classifiers) {
            boolean svm = clf.equals("svm");
            double[][] tx = x, fx = x;
            int[] ty = y, fy = y, tfold = fold;
            if (svm && cfg.tune && cfg.svmTuneRows > 0 && y.length > cfg.svmTuneRows) {
                int[] idx = stratifiedSubset(y, cfg.svmTuneRows, seed + 11);
                tx = pick(x, idx);
                ty = pick(y, idx);
                tfold = stratifiedFolds(ty, cfg.cvFolds, seed);
            }
            if (svm && cfg.svmFitRows > 0 && y.length > cfg.svmFitRows) {
                int[] idx = stratifiedSubset(y, cfg.svmFitRows, seed + 13);
                fx = pick(x, idx);
                fy = pick(y, idx);
            }
            List<Supplier<Model>> grid = grid(clf, seed, cfg.tune);
            Supplier<Model> bestModel = grid.get(0);
            if (grid.size() > 1) {
                double bestScore = -1;
                for (Supplier<Model> cand : grid) {
                    double sc = cvScore(cand, tx, ty, tfold, cfg.cvFolds);
                    if (sc > bestScore) {
                        bestScore = sc;
                        bestModel = cand;
                    }
                }
            }
            Model model = bestModel.get();
            model.fit(fx, fy);
            Metrics.Result r = Metrics.evaluate(model.scores(sp.teX), sp.teY, model.threshold());

            Row row = new Row();
            row.dataset = name;
            row.method = method;
            row.classifier = clf;
            row.split = split;
            row.osSeed = osSeed;
            row.osParams = osDesc;
            row.clfParams = model.describe();
            row.trainMin = trMin;
            row.trainMaj = y.length - trMin;
            row.synMin = res.synMin;
            row.synMaj = res.synMaj;
            row.m[0] = 100 * r.typeI;
            row.m[1] = 100 * r.typeII;
            row.m[2] = 100 * r.precision;
            row.m[3] = 100 * r.auprc;
            row.m[4] = 100 * r.auroc;
            rows.add(row);
        }
        return rows;
    }
    private static int tuneOversampler(Oversampler os, Split sp, long seed, EBSmote.Config cfg, int nCand) {
        int k = Math.max(2, cfg.osCvFolds);
        int[] fold = stratifiedFolds(sp.trY, k, seed + 5);
        double[] sum = new double[nCand];
        int[] cnt = new int[nCand];
        for (int f = 0; f < k; f++) {
            int nTr = 0, nVa = 0;
            for (int v : fold) if (v == f) nVa++; else nTr++;
            double[][] trX = new double[nTr][], vaX = new double[nVa][];
            int[] trY = new int[nTr], vaY = new int[nVa];
            int a = 0, b = 0;
            for (int i = 0; i < sp.trX.length; i++) {
                if (fold[i] == f) {
                    vaX[b] = sp.trX[i];
                    vaY[b++] = sp.trY[i];
                } else {
                    trX[a] = sp.trX[i];
                    trY[a++] = sp.trY[i];
                }
            }
            int pos = 0;
            for (int v : vaY) pos += v;
            if (pos == 0 || pos == nVa) continue; // AUROC undefined
            List<Cand> fc = os.candidates(trX, trY, seed + 17L * f + 1, cfg);
            for (int c = 0; c < Math.min(nCand, fc.size()); c++) {
                Resampled rr = fc.get(c).make.get();
                double s = 0;
                int used = 0;
                for (String clf : cfg.osTuneClf) {
                    Model m = proxyModel(clf, seed);
                    m.fit(rr.x, rr.y);
                    double auc = Metrics.auroc(m.scores(vaX), vaY);
                    if (!Double.isNaN(auc)) {
                        s += auc;
                        used++;
                    }
                }
                if (used > 0) {
                    sum[c] += s / used;
                    cnt[c]++;
                }
            }
        }
        int best = 0;
        double bestScore = -1;
        for (int c = 0; c < nCand; c++) {
            double sc = cnt[c] == 0 ? -1 : sum[c] / cnt[c];
            if (sc > bestScore) {
                bestScore = sc;
                best = c;
            }
        }
        return best;
    }
    private static Model proxyModel(String clf, long seed) {
        switch (clf) {
            case "dt": return new DecisionTree(6, 8);
            case "svm": return new SvmModel(1.0, SvmModel.Kernel.RBF);
            default: return new MlpModel(new int[] { 10 }, 0.01, seed);
        }
    }

    private static List<Supplier<Model>> grid(String clf, long seed, boolean tune) {
        List<Supplier<Model>> g = new ArrayList<>();
        switch (clf) {
            case "dt":
                if (!tune) {
                    g.add(() -> new DecisionTree(0, 2));
                    break;
                }
                for (int depth : new int[] { 2, 4, 6, 0 })
                    for (int split : new int[] { 2, 4, 8, 16 }) {
                        final int dd = depth, ss = split;
                        g.add(() -> new DecisionTree(dd, ss));
                    }
                break;
            case "svm":
                if (!tune) {
                    g.add(() -> new SvmModel(1.0, SvmModel.Kernel.RBF));
                    break;
                }
                for (double c : new double[] { 0.1, 1, 5, 10 })
                    for (SvmModel.Kernel kern : SvmModel.Kernel.values()) {
                        final double cc = c;
                        final SvmModel.Kernel kk = kern;
                        g.add(() -> new SvmModel(cc, kk));
                    }
                break;
            case "ann":
                if (!tune) {
                    g.add(() -> new MlpModel(new int[] { 100 }, 0.001, seed));
                    break;
                }
                for (int[] h : new int[][] { { 5 }, { 10 }, { 5, 5 }, { 10, 10 } })
                    for (double lr : new double[] { 0.001, 0.01, 0.1 }) {
                        final int[] hh = h;
                        final double ll = lr;
                        g.add(() -> new MlpModel(hh, ll, seed));
                    }
                break;
            default:
                throw new IllegalArgumentException("unknown classifier '" + clf + "' (use dt, svm, ann)");
        }
        return g;
    }

    private static double cvScore(Supplier<Model> factory, double[][] x, int[] y, int[] fold, int k) {
        double sum = 0;
        int used = 0;
        for (int f = 0; f < k; f++) {
            int nTr = 0, nVa = 0;
            for (int v : fold) if (v == f) nVa++; else nTr++;
            double[][] trX = new double[nTr][], vaX = new double[nVa][];
            int[] trY = new int[nTr], vaY = new int[nVa];
            int a = 0, b = 0;
            for (int i = 0; i < x.length; i++) {
                if (fold[i] == f) {
                    vaX[b] = x[i];
                    vaY[b++] = y[i];
                } else {
                    trX[a] = x[i];
                    trY[a++] = y[i];
                }
            }
            Model m = factory.get();
            m.fit(trX, trY);
            double auc = Metrics.auroc(m.scores(vaX), vaY);
            if (!Double.isNaN(auc)) {
                sum += auc;
                used++;
            }
        }
        return used == 0 ? 0 : sum / used;
    }

    private static int[] stratifiedSubset(int[] y, int max, long seed) {
        Random rnd = new Random(seed);
        double keep = (double) max / y.length;
        List<Integer> out = new ArrayList<>();
        for (int cls = 0; cls <= 1; cls++) {
            List<Integer> c = new ArrayList<>();
            for (int i = 0; i < y.length; i++) if (y[i] == cls) c.add(i);
            Collections.shuffle(c, rnd);
            int n = Math.min(c.size(), Math.max(Math.min(c.size(), 10), (int) Math.round(c.size() * keep)));
            out.addAll(c.subList(0, n));
        }
        Collections.sort(out);
        int[] a = new int[out.size()];
        for (int i = 0; i < a.length; i++) a[i] = out.get(i);
        return a;
    }

    private static double[][] pick(double[][] x, int[] idx) {
        double[][] o = new double[idx.length][];
        for (int i = 0; i < idx.length; i++) o[i] = x[idx[i]];
        return o;
    }

    private static int[] pick(int[] y, int[] idx) {
        int[] o = new int[idx.length];
        for (int i = 0; i < idx.length; i++) o[i] = y[idx[i]];
        return o;
    }

    private static int[] stratifiedFolds(int[] y, int k, long seed) {
        Random rnd = new Random(seed);
        int[] fold = new int[y.length];
        for (int cls = 0; cls <= 1; cls++) {
            List<Integer> idx = new ArrayList<>();
            for (int i = 0; i < y.length; i++) if (y[i] == cls) idx.add(i);
            Collections.shuffle(idx, rnd);
            for (int p = 0; p < idx.size(); p++) fold[idx.get(p)] = p % k;
        }
        return fold;
    }

    private static Data load(EBSmote.Job job, EBSmote.Config cfg) throws IOException {
        List<String[]> rows = EBSmoteBorderSelector.readRows(job.file, cfg.hasHeader);
        if (rows.isEmpty()) throw new IOException("no data rows");
        Data d = new Data();
        d.auto = job.minorityLabel == null;
        d.minLabel = d.auto ? EBSmoteBorderSelector.detectMinorityLabel(rows) : job.minorityLabel;
        int nf = rows.get(0).length - 1;
        d.x = new double[rows.size()][nf];
        d.y = new int[rows.size()];
        int line = cfg.hasHeader ? 1 : 0;
        for (int i = 0; i < rows.size(); i++) {
            String[] p = rows.get(i);
            line++;
            if (p.length - 1 != nf)
                throw new IOException("line " + line + " has " + (p.length - 1) + " features, expected " + nf);
            for (int f = 0; f < nf; f++) {
                try {
                    d.x[i][f] = Double.parseDouble(p[f].trim());
                } catch (NumberFormatException e) {
                    throw new IOException("line " + line + ", column " + (f + 1) + ": non-numeric value '"
                            + p[f].trim() + "'");
                }
            }
            d.y[i] = p[nf].trim().equals(d.minLabel) ? 1 : 0;
        }
        int pos = 0;
        for (int v : d.y) pos += v;
        if (pos == 0) throw new IOException("minority label '" + d.minLabel + "' not found in the last column");
        if (pos == d.y.length) throw new IOException("dataset contains only one class");
        return d;
    }

    private static Data subsample(Data d, int max, long seed) {
        Random rnd = new Random(seed * 7 + 1);
        double keep = (double) max / d.y.length;
        List<Integer> idx = new ArrayList<>();
        for (int cls = 0; cls <= 1; cls++) {
            List<Integer> c = new ArrayList<>();
            for (int i = 0; i < d.y.length; i++) if (d.y[i] == cls) c.add(i);
            Collections.shuffle(c, rnd);
            int n = Math.max(Math.min(c.size(), 10), (int) Math.round(c.size() * keep));
            idx.addAll(c.subList(0, Math.min(n, c.size())));
        }
        Collections.sort(idx);
        Data o = new Data();
        o.x = rowsOf(d.x, idx);
        o.y = labelsOf(d.y, idx);
        o.minLabel = d.minLabel;
        o.auto = d.auto;
        System.out.println("  --max-samples: using a stratified subsample of " + o.y.length + " of " + d.y.length + " rows");
        return o;
    }

    private static Split makeSplit(Data d, EBSmote.Config cfg, int splitIdx) {
        Random rnd = new Random(cfg.gen.seed * 100003L + splitIdx);
        List<Integer> train = new ArrayList<>(), test = new ArrayList<>();
        for (int cls = 0; cls <= 1; cls++) { // stratified: same class ratio in train and test
            List<Integer> idx = new ArrayList<>();
            for (int i = 0; i < d.y.length; i++) if (d.y[i] == cls) idx.add(i);
            Collections.shuffle(idx, rnd);
            int nTest = (int) Math.round(idx.size() * cfg.testSize);
            if (idx.size() >= 2) nTest = Math.max(1, Math.min(idx.size() - 1, nTest));
            test.addAll(idx.subList(0, nTest));
            train.addAll(idx.subList(nTest, idx.size()));
        }
        Collections.shuffle(train, rnd);
        Split s = new Split();
        s.trX = rowsOf(d.x, train);
        s.trY = labelsOf(d.y, train);
        s.teX = rowsOf(d.x, test);
        s.teY = labelsOf(d.y, test);
        if (cfg.scale) { 
            int nf = d.x[0].length;
            double[] mean = new double[nf], sd = new double[nf];
            for (double[] r : s.trX) for (int f = 0; f < nf; f++) mean[f] += r[f];
            for (int f = 0; f < nf; f++) mean[f] /= s.trX.length;
            for (double[] r : s.trX) for (int f = 0; f < nf; f++) sd[f] += (r[f] - mean[f]) * (r[f] - mean[f]);
            for (int f = 0; f < nf; f++) {
                sd[f] = Math.sqrt(sd[f] / s.trX.length);
                if (sd[f] == 0) sd[f] = 1;
            }
            for (double[] r : s.trX) for (int f = 0; f < nf; f++) r[f] = (r[f] - mean[f]) / sd[f];
            for (double[] r : s.teX) for (int f = 0; f < nf; f++) r[f] = (r[f] - mean[f]) / sd[f];
        }
        return s;
    }

    private static double[][] rowsOf(double[][] x, List<Integer> idx) {
        double[][] out = new double[idx.size()][];
        for (int i = 0; i < out.length; i++) out[i] = x[idx.get(i)].clone();
        return out;
    }

    private static int[] labelsOf(int[] y, List<Integer> idx) {
        int[] out = new int[idx.size()];
        for (int i = 0; i < out.length; i++) out[i] = y[idx.get(i)];
        return out;
    }


    private static void printDataset(List<Row> rows) {
        Map<String, double[][]> agg = Reports.aggregate(rows);
        System.out.printf("  %-22s %-4s %8s %8s %9s %8s %8s%n", "method", "clf", "TypeI", "TypeII", "Precision",
                "AUPRC", "AUROC");
        for (Map.Entry<String, double[][]> e : agg.entrySet()) {
            String[] k = e.getKey().split("\\|");
            double[] m = e.getValue()[0];
            System.out.printf(Locale.ROOT, "  %-22s %-4s %8.2f %8.2f %9.2f %8.2f %8.2f%n", k[1], k[2], m[0], m[1],
                    m[2], m[3], m[4]);
        }
    }
}
