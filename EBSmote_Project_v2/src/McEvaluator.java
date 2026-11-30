import java.io.BufferedWriter;
import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardOpenOption;
import java.util.ArrayList;
import java.util.Collections;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Random;
import java.util.concurrent.Callable;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.Future;
import java.util.function.Supplier;

/**
 * Multiclass experiment (the extension of this project). Protocol = the binary protocol of the paper, with
 * class-wise stratified splits and macro-averaged one-vs-rest metrics (see McMetrics):
 *
 *   (1) stratified 80 % : 20 % split (every class is split separately, at least one test sample per class)
 *   (2) z-scoring with training statistics
 *   (3) oversampling of the TRAINING set only; the oversampler parameters are chosen by cross-validation
 *       (macro AUROC of a proxy classifier on validation folds that are never oversampled)
 *   (4) grid search with k-fold cross-validation of the classifier hyper-parameters on the oversampled data
 *       (selection metric: macro AUROC), the classifiers are decision tree (native multiclass),
 *       SVM and ANN (one-vs-rest)
 *   (5) test on the untouched test set
 *
 * Outputs (folder --out):  mc_detailed.csv, mc_per_class_recall.csv, mc_dataset_description.csv and, in the
 * sub-folder "tables", one file per table (McReports).
 */
final class McEvaluator {

    static final String DETAILED = "mc_detailed.csv";
    static final String PERCLASS = "mc_per_class_recall.csv";
    static final String DESCRIPTION = "mc_dataset_description.csv";
    static final String HEADER = "dataset,method,classifier,split,os_seed,train_rows,synthetic_total,synthetic_per_class,"
            + "MacroTypeI_pct,MacroTypeII_pct,MacroPrecision_pct,MacroF1_pct,GMean_pct,MacroAUPRC_pct,MacroAUROC_pct,"
            + "Accuracy_pct,oversampler_params,classifier_params";

    static final class Data {
        double[][] x;
        int[] y;
        String[] names;     // class names, index = class id (largest class first)
        int k;
    }

    private static final class Split {
        double[][] trX, teX;
        int[] trY, teY;
    }

    static final class Row {
        String dataset, method, classifier, osParams = "", clfParams = "", synPerClass = "";
        int split, osSeed, trainRows, synTotal;
        double[] m = new double[McMetrics.NAMES.length];   // percent
        double[] recall;                                   // percent per class
    }

    // ---------------------------------------------------------------- entry points

    static void run(EBSmote.Config cfg, List<EBSmote.Job> jobs) throws IOException {
        Files.createDirectories(cfg.outDir);
        Path detailed = cfg.outDir.resolve(DETAILED), perClass = cfg.outDir.resolve(PERCLASS), desc = cfg.outDir.resolve(DESCRIPTION);
        if (cfg.reportOnly) {
            McReports.generate(cfg);
            return;
        }
        if (cfg.methods == null) cfg.methods = new ArrayList<>(McOversamplers.MAIN);
        System.out.println("MULTICLASS EVALUATION | profile=" + cfg.profile + " methods=" + cfg.methods);
        System.out.println("  classifiers=" + cfg.classifiers + " splits=" + cfg.splits + " os-seeds=" + cfg.osSeeds
                + " test=" + cfg.testSize + " clf-tuning=" + (cfg.tune ? "on (cv=" + cfg.cvFolds + ")" : "off")
                + " os-grid=" + cfg.osGrid + " scale=" + cfg.scale);
        write(detailed, HEADER + "\n", false);
        write(perClass, "dataset,method,classifier,split,os_seed,class_id,class_name,class_size,recall_pct\n", false);
        write(desc, "dataset,features,samples,classes,largest_class,smallest_class,imbalance_ratio,class_sizes\n", false);

        ExecutorService ex = Executors.newFixedThreadPool(cfg.threads);
        long t0 = System.currentTimeMillis();
        int k = 0;
        for (EBSmote.Job job : jobs) {
            k++;
            String name = job.file.getFileName().toString().replaceAll("\\.[^.]*$", "");
            System.out.println("\n[" + k + "/" + jobs.size() + "] " + job.file);
            Data d = load(job.file, cfg.hasHeader);
            int[] size = new int[d.k];
            for (int c : d.y) size[c]++;
            StringBuilder sz = new StringBuilder();
            for (int c = 0; c < d.k; c++) sz.append(c == 0 ? "" : ";").append(d.names[c]).append(':').append(size[c]);
            write(desc, String.format(Locale.ROOT, "%s,%d,%d,%d,%d,%d,%.2f,%s%n", name, d.x[0].length, d.y.length, d.k, size[0],
                    size[d.k - 1], (double) size[0] / size[d.k - 1], sz), true);
            System.out.println("  Loaded " + d.y.length + " samples, " + d.x[0].length + " features, " + d.k + " classes: " + sz);

            List<Future<List<Row>>> fs = new ArrayList<>();
            for (int s = 0; s < cfg.splits; s++) {
                final Split sp = makeSplit(d, cfg, s);
                for (String method : cfg.methods) {
                    int seeds = method.equals("none") ? 1 : cfg.osSeeds;
                    for (int o = 0; o < seeds; o++) {
                        final int split = s, os = o;
                        final String m = method;
                        fs.add(ex.submit((Callable<List<Row>>) () -> runTask(name, m, d, split, os, sp, cfg)));
                    }
                }
            }
            StringBuilder rows = new StringBuilder(), pc = new StringBuilder();
            int done = 0;
            for (Future<List<Row>> f : fs) {
                try {
                    for (Row r : f.get()) {
                        rows.append(format(r)).append('\n');
                        for (int c = 0; c < d.k; c++)
                            pc.append(String.format(Locale.ROOT, "%s,%s,%s,%d,%d,%d,%s,%d,%.4f%n", r.dataset, r.method, r.classifier,
                                    r.split, r.osSeed, c, d.names[c].replace(',', ' '), size[c], r.recall[c]));
                    }
                } catch (Exception e) {
                    throw new IOException("task failed: " + e, e);
                }
                done++;
                if (done % 10 == 0 || done == fs.size())
                    System.out.printf(Locale.ROOT, "  progress: %d/%d tasks (%.1f min elapsed)%n", done, fs.size(),
                            (System.currentTimeMillis() - t0) / 60000.0);
            }
            write(detailed, rows.toString(), true);
            write(perClass, pc.toString(), true);
        }
        ex.shutdown();
        System.out.println("\nDone in " + (System.currentTimeMillis() - t0) / 1000.0 + " s");
        McReports.generate(cfg);
    }

    /** Plain mode (no --evaluate): run MC-EB-SMOTE on whole data sets and write the border / synthetic samples. */
    static void runPlain(EBSmote.Config cfg, List<EBSmote.Job> jobs) throws IOException {
        Files.createDirectories(cfg.outDir);
        EBSmoteMulticlass.Params p = new EBSmoteMulticlass.Params();
        p.m = cfg.mAlpha;
        p.lambda = cfg.lambda;
        p.r = cfg.gen.r;
        p.expandMinor = cfg.gen.expandA;
        p.expandMajor = cfg.gen.expandB;
        p.v = cfg.gen.vA;
        p.w = cfg.gen.wA;
        p.generateMajor = cfg.gen.generateMajority;
        p.seed = cfg.gen.seed;
        for (EBSmote.Job job : jobs) {
            String name = job.file.getFileName().toString().replaceAll("\\.[^.]*$", "");
            Data d = load(job.file, cfg.hasHeader);
            EBSmoteMulticlass.Border b = EBSmoteMulticlass.select(d.x, d.y, d.k, Math.min(p.m, d.x.length - 1), p.lambda, true);
            EBSmoteMulticlass.Generated g = EBSmoteMulticlass.generate(d.x, d.y, d.k, b, p);
            int[] size = new int[d.k];
            for (int c : d.y) size[c]++;
            System.out.println("\n" + name + ": " + d.y.length + " samples, " + d.k + " classes | m=" + p.m + " lambda=" + p.lambda
                    + " r=" + p.r + " ExpandMinor=" + p.expandMinor + " ExpandMajor=" + p.expandMajor);
            System.out.printf(Locale.ROOT, "  %-12s %7s %7s %7s %7s %10s %7s%n", "class", "size", "safe", "border", "outlier", "synthetic", "after");
            for (int c = 0; c < d.k; c++)
                System.out.printf(Locale.ROOT, "  %-12s %7d %7d %7d %7d %10d %7d%n", d.names[c], size[c], b.counts[c][0], b.counts[c][1],
                        b.counts[c][2], g.perClass[c], size[c] + g.perClass[c]);
            if (g.note.length() > 0) System.out.println("  note: " + g.note);
            Path dir = cfg.outDir.resolve(name);
            Files.createDirectories(dir);
            try (BufferedWriter bw = Files.newBufferedWriter(dir.resolve("mc_border_samples.csv"), StandardCharsets.UTF_8);
                    BufferedWriter bs = Files.newBufferedWriter(dir.resolve("mc_synthetic_samples.csv"), StandardCharsets.UTF_8);
                    BufferedWriter br = Files.newBufferedWriter(dir.resolve("mc_resampled_dataset.csv"), StandardCharsets.UTF_8)) {
                String hdr = header(d.x[0].length);
                bw.write(hdr + "\n");
                bs.write(hdr + "\n");
                br.write(hdr + "\n");
                for (int i = 0; i < d.x.length; i++) {
                    String line = line(d.x[i], d.names[d.y[i]]);
                    br.write(line + "\n");
                    if (b.category[i] == 1) bw.write(line + "\n");
                }
                for (int i = 0; i < g.x.size(); i++) {
                    String line = line(g.x.get(i), d.names[g.y.get(i)]);
                    bs.write(line + "\n");
                    br.write(line + "\n");
                }
            }
            System.out.println("  written to " + dir.toAbsolutePath());
        }
    }

    private static String header(int nf) {
        StringBuilder sb = new StringBuilder();
        for (int i = 0; i < nf; i++) sb.append("f").append(i).append(",");
        return sb.append("class").toString();
    }

    private static String line(double[] f, String cls) {
        StringBuilder sb = new StringBuilder();
        for (double v : f) sb.append(String.format(Locale.ROOT, "%.6f,", v));
        return sb.append(cls).toString();
    }

    private static void write(Path p, String text, boolean append) throws IOException {
        if (append) Files.write(p, text.getBytes(StandardCharsets.UTF_8), StandardOpenOption.CREATE, StandardOpenOption.APPEND);
        else Files.write(p, text.getBytes(StandardCharsets.UTF_8));
    }

    static String format(Row r) {
        return String.format(Locale.ROOT, "%s,%s,%s,%d,%d,%d,%d,%s,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%s,%s", r.dataset, r.method,
                r.classifier, r.split, r.osSeed, r.trainRows, r.synTotal, r.synPerClass, r.m[0], r.m[1], r.m[2], r.m[3], r.m[4], r.m[5],
                r.m[6], r.m[7], r.osParams.replace(',', ' '), r.clfParams.replace(',', ' '));
    }

    // ---------------------------------------------------------------- loading and splitting

    static Data load(Path file, boolean hasHeader) throws IOException {
        List<String[]> rows = EBSmoteBorderSelector.readRows(file, hasHeader);
        if (rows.isEmpty()) throw new IOException("no data rows in " + file);
        int nf = rows.get(0).length - 1;
        Map<String, Integer> cnt = new LinkedHashMap<>();
        for (String[] r : rows) cnt.merge(r[nf].trim(), 1, Integer::sum);
        List<String> names = new ArrayList<>(cnt.keySet());
        names.sort((a, b) -> cnt.get(b) != cnt.get(a).intValue() ? Integer.compare(cnt.get(b), cnt.get(a)) : a.compareTo(b));
        Data d = new Data();
        d.k = names.size();
        if (d.k < 2) throw new IOException("data set has only one class");
        d.names = names.toArray(new String[0]);
        d.x = new double[rows.size()][nf];
        d.y = new int[rows.size()];
        for (int i = 0; i < rows.size(); i++) {
            String[] p = rows.get(i);
            if (p.length - 1 != nf) throw new IOException("row " + (i + 1) + " has " + (p.length - 1) + " features, expected " + nf);
            for (int f = 0; f < nf; f++) {
                try {
                    d.x[i][f] = Double.parseDouble(p[f].trim());
                } catch (NumberFormatException e) {
                    throw new IOException("row " + (i + 1) + ", column " + (f + 1) + ": non-numeric value '" + p[f].trim() + "'");
                }
            }
            d.y[i] = names.indexOf(p[nf].trim());
        }
        return d;
    }

    private static Split makeSplit(Data d, EBSmote.Config cfg, int splitIdx) {
        Random rnd = new Random(cfg.gen.seed * 100003L + splitIdx);
        List<Integer> train = new ArrayList<>(), test = new ArrayList<>();
        for (int c = 0; c < d.k; c++) {
            List<Integer> idx = new ArrayList<>();
            for (int i = 0; i < d.y.length; i++) if (d.y[i] == c) idx.add(i);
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
        double[][] o = new double[idx.size()][];
        for (int i = 0; i < o.length; i++) o[i] = x[idx.get(i)].clone();
        return o;
    }

    private static int[] labelsOf(int[] y, List<Integer> idx) {
        int[] o = new int[idx.size()];
        for (int i = 0; i < o.length; i++) o[i] = y[idx.get(i)];
        return o;
    }

    /** class-wise stratified folds */
    private static int[] folds(int[] y, int k, int nFolds, long seed) {
        Random rnd = new Random(seed);
        int[] fold = new int[y.length];
        for (int c = 0; c < k; c++) {
            List<Integer> idx = new ArrayList<>();
            for (int i = 0; i < y.length; i++) if (y[i] == c) idx.add(i);
            Collections.shuffle(idx, rnd);
            for (int p = 0; p < idx.size(); p++) fold[idx.get(p)] = p % nFolds;
        }
        return fold;
    }

    // ---------------------------------------------------------------- one task

    private static List<Row> runTask(String name, String method, Data d, int split, int osSeed, Split sp, EBSmote.Config cfg) {
        long seed = cfg.gen.seed + 7919L * split + 31L * osSeed;
        McOversampler os = McOversamplers.get(method);
        List<McCand> cands = os.candidates(sp.trX, sp.trY, d.k, seed, cfg);
        int best = cands.size() > 1 ? tuneOversampler(os, sp, d.k, seed, cfg, cands.size()) : 0;
        McResampled res = cands.get(best).make.get();
        int[] fold = cfg.tune ? folds(res.y, d.k, cfg.cvFolds, seed) : null;

        List<Row> rows = new ArrayList<>();
        for (String clf : cfg.classifiers) {
            List<Supplier<McModel>> grid = grid(clf, seed, cfg.tune);
            Supplier<McModel> bestModel = grid.get(0);
            if (grid.size() > 1) {
                double bestScore = -1;
                for (Supplier<McModel> cand : grid) {
                    double sc = cvScore(cand, res.x, res.y, fold, cfg.cvFolds, d.k);
                    if (sc > bestScore) {
                        bestScore = sc;
                        bestModel = cand;
                    }
                }
            }
            McModel model = bestModel.get();
            model.fit(res.x, res.y, d.k);
            McMetrics.Result r = McMetrics.evaluate(model.scores(sp.teX), sp.teY, d.k);
            Row row = new Row();
            row.dataset = name;
            row.method = method;
            row.classifier = clf;
            row.split = split;
            row.osSeed = osSeed;
            row.osParams = cands.get(best).desc;
            row.clfParams = model.describe();
            row.trainRows = res.y.length;
            row.synTotal = res.total();
            StringBuilder sb = new StringBuilder();
            for (int c = 0; c < d.k; c++) sb.append(c == 0 ? "" : ";").append(res.syn[c]);
            row.synPerClass = sb.toString();
            for (int j = 0; j < row.m.length; j++) row.m[j] = 100 * r.m[j];
            row.recall = new double[d.k];
            for (int c = 0; c < d.k; c++) row.recall[c] = 100 * r.recall[c];
            rows.add(row);
        }
        return rows;
    }

    private static int tuneOversampler(McOversampler os, Split sp, int k, long seed, EBSmote.Config cfg, int nCand) {
        int nf = Math.max(2, cfg.osCvFolds);
        int[] fold = folds(sp.trY, k, nf, seed + 5);
        double[] sum = new double[nCand];
        int[] cnt = new int[nCand];
        for (int f = 0; f < nf; f++) {
            int nTr = 0, nVa = 0;
            for (int v : fold) if (v == f) nVa++; else nTr++;
            double[][] trX = new double[nTr][], vaX = new double[nVa][];
            int[] trY = new int[nTr], vaY = new int[nVa];
            int a = 0, b = 0;
            for (int i = 0; i < sp.trX.length; i++) {
                if (fold[i] == f) { vaX[b] = sp.trX[i]; vaY[b++] = sp.trY[i]; }
                else { trX[a] = sp.trX[i]; trY[a++] = sp.trY[i]; }
            }
            int[] present = new int[k];
            for (int v : trY) present[v]++;
            boolean ok = true;
            for (int c = 0; c < k; c++) if (present[c] == 0) ok = false;
            if (!ok) continue;
            List<McCand> fc = os.candidates(trX, trY, k, seed + 17L * f + 1, cfg);
            for (int c = 0; c < Math.min(nCand, fc.size()); c++) {
                McResampled rr = fc.get(c).make.get();
                double s = 0;
                int used = 0;
                for (String clf : cfg.osTuneClf) {
                    McModel m = proxy(clf, seed);
                    m.fit(rr.x, rr.y, k);
                    double auc = McMetrics.macroAuroc(m.scores(vaX), vaY, k);
                    if (!Double.isNaN(auc)) { s += auc; used++; }
                }
                if (used > 0) { sum[c] += s / used; cnt[c]++; }
            }
        }
        int best = 0;
        double bestScore = -1;
        for (int c = 0; c < nCand; c++) {
            double sc = cnt[c] == 0 ? -1 : sum[c] / cnt[c];
            if (sc > bestScore) { bestScore = sc; best = c; }
        }
        return best;
    }

    private static McModel proxy(String clf, long seed) {
        switch (clf) {
            case "dt": return new McTree(6, 8);
            case "svm": return new McOvr(() -> new SvmModel(1.0, SvmModel.Kernel.RBF));
            default: return new McOvr(() -> new MlpModel(new int[] { 10 }, 0.01, seed));
        }
    }

    private static double cvScore(Supplier<McModel> factory, double[][] x, int[] y, int[] fold, int nFolds, int k) {
        double sum = 0;
        int used = 0;
        for (int f = 0; f < nFolds; f++) {
            int nTr = 0, nVa = 0;
            for (int v : fold) if (v == f) nVa++; else nTr++;
            double[][] trX = new double[nTr][], vaX = new double[nVa][];
            int[] trY = new int[nTr], vaY = new int[nVa];
            int a = 0, b = 0;
            for (int i = 0; i < x.length; i++) {
                if (fold[i] == f) { vaX[b] = x[i]; vaY[b++] = y[i]; }
                else { trX[a] = x[i]; trY[a++] = y[i]; }
            }
            McModel m = factory.get();
            m.fit(trX, trY, k);
            double auc = McMetrics.macroAuroc(m.scores(vaX), vaY, k);
            if (!Double.isNaN(auc)) { sum += auc; used++; }
        }
        return used == 0 ? 0 : sum / used;
    }

    /** same hyper-parameter grids as the binary study (Section IV-B of the paper) */
    private static List<Supplier<McModel>> grid(String clf, long seed, boolean tune) {
        List<Supplier<McModel>> g = new ArrayList<>();
        switch (clf) {
            case "dt":
                if (!tune) { g.add(() -> new McTree(0, 2)); break; }
                for (int depth : new int[] { 2, 4, 6, 0 })
                    for (int split : new int[] { 2, 4, 8, 16 }) {
                        final int dd = depth, ss = split;
                        g.add(() -> new McTree(dd, ss));
                    }
                break;
            case "svm":
                if (!tune) { g.add(() -> new McOvr(() -> new SvmModel(1.0, SvmModel.Kernel.RBF))); break; }
                for (double c : new double[] { 0.1, 1, 5, 10 })
                    for (SvmModel.Kernel kern : SvmModel.Kernel.values()) {
                        final double cc = c;
                        final SvmModel.Kernel kk = kern;
                        g.add(() -> new McOvr(() -> new SvmModel(cc, kk)));
                    }
                break;
            case "ann":
                if (!tune) { g.add(() -> new McOvr(() -> new MlpModel(new int[] { 100 }, 0.001, seed))); break; }
                for (int[] h : new int[][] { { 5 }, { 10 }, { 5, 5 }, { 10, 10 } })
                    for (double lr : new double[] { 0.001, 0.01, 0.1 }) {
                        final int[] hh = h;
                        final double ll = lr;
                        g.add(() -> new McOvr(() -> new MlpModel(hh, ll, seed)));
                    }
                break;
            default:
                throw new IllegalArgumentException("unknown classifier '" + clf + "'");
        }
        return g;
    }
}
