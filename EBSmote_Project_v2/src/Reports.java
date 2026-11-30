import java.io.BufferedWriter;
import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.HashSet;
import java.util.LinkedHashMap;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Set;

/**
 * Builds the combined result files (all datasets together) from all_datasets_detailed.csv:
 *
 *   all_datasets_summary.csv        mean and std per dataset x method x classifier   (the paper's supplement)
 *   table_IV_average_rank.csv       Table IV  - average rank over datasets, panels A-E, DT/SVM/ANN/Average
 *   table_V_wilcoxon.csv            Table V   - Wilcoxon signed-rank test, EB-Smote vs every other method
 *   table_VI_ablation_process.csv   Table VI  - EB-Smote vs -select / -generate (mean performance %)
 *   table_VII_ablation_objects.csv  Table VII - EB-Smote vs -majority / -minority (mean performance %)
 *   table_mean_performance.csv      mean performance (%) of all compared methods (companion to Table IV)
 *   fig5_auroc_std.csv              Fig. 5    - mean AUROC and its standard deviation over oversampling seeds
 *   table_III_dataset_description.csv  Table III (written by the evaluator)
 *
 * Ablation tables need the methods ebsmote-select, ebsmote-generate, ebsmote-minority-only and
 * ebsmote-majority-only in the run (use --methods all). Tables whose methods are missing are skipped.
 */
final class Reports {

    private Reports() {
    }

    private static final String[] CLF_ORDER = { "dt", "svm", "ann" };
    // paper order of the panels: A Type I, B Type II, C Precision, D PRAUC, E AUROC
    private static final int[] PANEL_ORDER = { 0, 1, 2, 3, 4 };
    private static final String[] PANEL_NAME = { "A: Type I accuracy (%)", "B: Type II accuracy (%)", "C: Precision (%)",
            "D: PRAUC (%)", "E: AUROC (%)" };

    // ---------------------------------------------------------------
    // reading
    // ---------------------------------------------------------------

    static Set<String> datasetsIn(Path detailed) throws IOException {
        Set<String> s = new LinkedHashSet<>();
        boolean first = true;
        for (String l : Files.readAllLines(detailed, StandardCharsets.UTF_8)) {
            if (first) { first = false; continue; }
            int c = l.indexOf(',');
            if (c > 0) s.add(l.substring(0, c));
        }
        return s;
    }

    static List<EBSmoteEvaluator.Row> read(Path detailed) throws IOException {
        List<EBSmoteEvaluator.Row> rows = new ArrayList<>();
        boolean first = true;
        for (String l : Files.readAllLines(detailed, StandardCharsets.UTF_8)) {
            if (first) { first = false; continue; }
            if (l.isBlank()) continue;
            String[] p = l.split(",", -1);
            if (p.length < 16) continue;
            EBSmoteEvaluator.Row r = new EBSmoteEvaluator.Row();
            r.dataset = p[0];
            r.method = p[1];
            r.classifier = p[2];
            r.split = Integer.parseInt(p[3]);
            r.osSeed = Integer.parseInt(p[4]);
            r.trainMin = Integer.parseInt(p[5]);
            r.trainMaj = Integer.parseInt(p[6]);
            r.synMin = Integer.parseInt(p[7]);
            r.synMaj = Integer.parseInt(p[8]);
            for (int j = 0; j < 5; j++) r.m[j] = Double.parseDouble(p[9 + j]);
            r.osParams = p[14];
            r.clfParams = p[15];
            rows.add(r);
        }
        return rows;
    }

    /** key = dataset|method|classifier -> { mean[5], std[5] } over the repetitions */
    static Map<String, double[][]> aggregate(List<EBSmoteEvaluator.Row> rows) {
        Map<String, List<EBSmoteEvaluator.Row>> groups = new LinkedHashMap<>();
        for (EBSmoteEvaluator.Row r : rows)
            groups.computeIfAbsent(r.dataset + "|" + r.method + "|" + r.classifier, k -> new ArrayList<>()).add(r);
        Map<String, double[][]> out = new LinkedHashMap<>();
        for (Map.Entry<String, List<EBSmoteEvaluator.Row>> e : groups.entrySet()) {
            double[][] ms = new double[2][5];
            for (int j = 0; j < 5; j++) {
                double sum = 0;
                int n = 0;
                for (EBSmoteEvaluator.Row r : e.getValue()) if (!Double.isNaN(r.m[j])) { sum += r.m[j]; n++; }
                double mean = n == 0 ? Double.NaN : sum / n;
                double var = 0;
                for (EBSmoteEvaluator.Row r : e.getValue()) if (!Double.isNaN(r.m[j])) var += (r.m[j] - mean) * (r.m[j] - mean);
                ms[0][j] = mean;
                ms[1][j] = n > 1 ? Math.sqrt(var / (n - 1)) : 0;
            }
            out.put(e.getKey(), ms);
        }
        return out;
    }

    // ---------------------------------------------------------------
    // main entry
    // ---------------------------------------------------------------

    static void generate(EBSmote.Config cfg) throws IOException {
        Path dir = cfg.outDir;
        Path detailed = dir.resolve(EBSmoteEvaluator.DETAILED);
        if (!Files.exists(detailed)) {
            System.err.println("No " + EBSmoteEvaluator.DETAILED + " in " + dir + " - nothing to report.");
            return;
        }
        List<EBSmoteEvaluator.Row> rows = read(detailed);
        if (rows.isEmpty()) {
            System.err.println("No result rows found - nothing to report.");
            return;
        }
        Map<String, double[][]> agg = aggregate(rows);

        List<String> datasets = new ArrayList<>(), methods = new ArrayList<>(), clfs = new ArrayList<>();
        for (EBSmoteEvaluator.Row r : rows) {
            if (!datasets.contains(r.dataset)) datasets.add(r.dataset);
            if (!methods.contains(r.method)) methods.add(r.method);
            if (!clfs.contains(r.classifier)) clfs.add(r.classifier);
        }
        clfs.sort((a, b) -> Integer.compare(idx(CLF_ORDER, a), idx(CLF_ORDER, b)));

        writeSummary(agg, dir.resolve("all_datasets_summary.csv"));

        List<String> main = present(Oversamplers.MAIN, methods);
        if (main.size() >= 2) {
            double[][][] rank = rankTable(agg, datasets, main, clfs);
            writeGroup(dir.resolve("table_IV_average_rank.csv"), main, clfs, rank, "avg_rank");
            printRank(main, clfs, rank, datasets.size());
            writeGroup(dir.resolve("table_mean_performance.csv"), main, clfs, meanTable(agg, datasets, main, clfs), "mean_pct");
            if (main.contains("ebsmote")) writeWilcoxon(agg, datasets, main, clfs, dir.resolve("table_V_wilcoxon.csv"));
            writeFig5(rows, agg, datasets, main, clfs, dir.resolve("fig5_auroc_std.csv"));
        }
        List<String> proc = present(Oversamplers.PROCESS, methods);
        if (proc.size() >= 2 && proc.contains("ebsmote"))
            writeGroup(dir.resolve("table_VI_ablation_process.csv"), proc, clfs, meanTable(agg, datasets, proc, clfs), "mean_pct");
        List<String> obj = present(Oversamplers.OBJECTS, methods);
        if (obj.size() >= 2 && obj.contains("ebsmote"))
            writeGroup(dir.resolve("table_VII_ablation_objects.csv"), obj, clfs, meanTable(agg, datasets, obj, clfs), "mean_pct");

        System.out.println("\nCombined result files written to " + dir.toAbsolutePath() + ":");
        try (java.util.stream.Stream<Path> st = Files.list(dir)) {
            st.filter(p -> p.getFileName().toString().endsWith(".csv")).sorted()
                    .forEach(p -> System.out.println("  " + p.getFileName()));
        }
    }

    private static int idx(String[] a, String s) {
        for (int i = 0; i < a.length; i++) if (a[i].equals(s)) return i;
        return a.length;
    }

    private static List<String> present(List<String> group, List<String> methods) {
        List<String> out = new ArrayList<>();
        for (String m : group) if (methods.contains(m)) out.add(m);
        return out;
    }

    // ---------------------------------------------------------------
    // tables
    // ---------------------------------------------------------------

    private static void writeSummary(Map<String, double[][]> agg, Path path) throws IOException {
        try (BufferedWriter bw = Files.newBufferedWriter(path, StandardCharsets.UTF_8)) {
            bw.write("dataset,method,classifier,TypeI_mean,TypeI_std,TypeII_mean,TypeII_std,Precision_mean,"
                    + "Precision_std,AUPRC_mean,AUPRC_std,AUROC_mean,AUROC_std");
            bw.newLine();
            for (Map.Entry<String, double[][]> e : agg.entrySet()) {
                StringBuilder sb = new StringBuilder(e.getKey().replace('|', ','));
                for (int j = 0; j < 5; j++)
                    sb.append(String.format(Locale.ROOT, ",%.4f,%.4f", e.getValue()[0][j], e.getValue()[1][j]));
                bw.write(sb.toString());
                bw.newLine();
            }
        }
    }

    /** [metric][method][clf + average] average rank over the datasets (1 = best, ties share the mean rank) */
    private static double[][][] rankTable(Map<String, double[][]> agg, List<String> datasets, List<String> group,
            List<String> clfs) {
        double[][][] sum = new double[5][group.size()][clfs.size()];
        int[] used = new int[clfs.size()];
        for (String ds : datasets)
            for (int c = 0; c < clfs.size(); c++) {
                boolean complete = true;
                for (String m : group) if (!agg.containsKey(ds + "|" + m + "|" + clfs.get(c))) complete = false;
                if (!complete) continue;
                used[c]++;
                for (int j = 0; j < 5; j++) {
                    double[] v = new double[group.size()];
                    for (int m = 0; m < v.length; m++) v[m] = agg.get(ds + "|" + group.get(m) + "|" + clfs.get(c))[0][j];
                    for (int m = 0; m < v.length; m++) {
                        double rank = 1;
                        int ties = 0;
                        for (int o = 0; o < v.length; o++) {
                            if (o == m) continue;
                            if (Math.abs(v[o] - v[m]) <= 1e-9) ties++;   // equal within rounding noise = tie
                            else if (v[o] > v[m]) rank++;
                        }
                        sum[j][m][c] += rank + ties / 2.0;
                    }
                }
            }
        double[][][] out = new double[5][group.size()][clfs.size() + 1];
        for (int j = 0; j < 5; j++)
            for (int m = 0; m < group.size(); m++) {
                double tot = 0;
                int cnt = 0;
                for (int c = 0; c < clfs.size(); c++) {
                    out[j][m][c] = used[c] == 0 ? Double.NaN : sum[j][m][c] / used[c];
                    if (!Double.isNaN(out[j][m][c])) { tot += out[j][m][c]; cnt++; }
                }
                out[j][m][clfs.size()] = cnt == 0 ? Double.NaN : tot / cnt;
            }
        return out;
    }

    /** [metric][method][clf + average] mean of the dataset means (percent), datasets where the whole group exists */
    private static double[][][] meanTable(Map<String, double[][]> agg, List<String> datasets, List<String> group,
            List<String> clfs) {
        double[][][] out = new double[5][group.size()][clfs.size() + 1];
        for (int j = 0; j < 5; j++)
            for (int m = 0; m < group.size(); m++) {
                double tot = 0;
                int cnt = 0;
                for (int c = 0; c < clfs.size(); c++) {
                    double s = 0;
                    int n = 0;
                    for (String ds : datasets) {
                        boolean complete = true;
                        for (String g : group) if (!agg.containsKey(ds + "|" + g + "|" + clfs.get(c))) complete = false;
                        if (!complete) continue;
                        double v = agg.get(ds + "|" + group.get(m) + "|" + clfs.get(c))[0][j];
                        if (!Double.isNaN(v)) { s += v; n++; }
                    }
                    out[j][m][c] = n == 0 ? Double.NaN : s / n;
                    if (n > 0) { tot += out[j][m][c]; cnt++; }
                }
                out[j][m][clfs.size()] = cnt == 0 ? Double.NaN : tot / cnt;
            }
        return out;
    }

    private static void writeGroup(Path path, List<String> group, List<String> clfs, double[][][] t, String valueName)
            throws IOException {
        try (BufferedWriter bw = Files.newBufferedWriter(path, StandardCharsets.UTF_8)) {
            StringBuilder h = new StringBuilder("panel,metric,method");
            for (String c : clfs) h.append(",").append(c.toUpperCase());
            h.append(",Average");
            bw.write(h.toString());
            bw.newLine();
            for (int pi = 0; pi < PANEL_ORDER.length; pi++) {
                int j = PANEL_ORDER[pi];
                for (int m = 0; m < group.size(); m++) {
                    StringBuilder sb = new StringBuilder(PANEL_NAME[pi].substring(0, 1) + "," + EBSmoteEvaluator.METRICS[j]
                            + "," + group.get(m));
                    for (int c = 0; c <= clfs.size(); c++) sb.append(String.format(Locale.ROOT, ",%.3f", t[j][m][c]));
                    bw.write(sb.toString());
                    bw.newLine();
                }
            }
        }
    }

    private static void printRank(List<String> group, List<String> clfs, double[][][] t, int nDatasets) {
        System.out.println("\nAverage rank over " + nDatasets + " dataset(s), 1 = best (paper Table IV)");
        for (int pi = 0; pi < PANEL_ORDER.length; pi++) {
            int j = PANEL_ORDER[pi];
            System.out.println("  Panel " + PANEL_NAME[pi]);
            for (int m = 0; m < group.size(); m++) {
                StringBuilder sb = new StringBuilder(String.format("    %-22s", group.get(m)));
                for (int c = 0; c < clfs.size(); c++) sb.append(String.format(Locale.ROOT, " %s=%5.2f", clfs.get(c), t[j][m][c]));
                sb.append(String.format(Locale.ROOT, "  avg=%5.2f", t[j][m][clfs.size()]));
                System.out.println(sb);
            }
        }
    }

    // ---------------------------------------------------------------
    // Wilcoxon signed-rank test (Table V)
    // ---------------------------------------------------------------

    private static void writeWilcoxon(Map<String, double[][]> agg, List<String> datasets, List<String> main,
            List<String> clfs, Path path) throws IOException {
        try (BufferedWriter bw = Files.newBufferedWriter(path, StandardCharsets.UTF_8)) {
            bw.write("comparison,n_pairs,PRAUC_Rplus,PRAUC_Rminus,PRAUC_p,PRAUC_significant,"
                    + "AUROC_Rplus,AUROC_Rminus,AUROC_p,AUROC_significant");
            bw.newLine();
            for (String other : main) {
                if (other.equals("ebsmote")) continue;
                StringBuilder sb = new StringBuilder("ebsmote vs " + other);
                double[][] res = new double[2][];
                int n = 0;
                for (int k = 0; k < 2; k++) {
                    int metric = k == 0 ? 3 : 4; // AUPRC, AUROC
                    List<Double> diff = new ArrayList<>();
                    for (String ds : datasets)
                        for (String c : clfs) {
                            double[][] a = agg.get(ds + "|ebsmote|" + c), b = agg.get(ds + "|" + other + "|" + c);
                            if (a != null && b != null && !Double.isNaN(a[0][metric]) && !Double.isNaN(b[0][metric]))
                                diff.add(a[0][metric] - b[0][metric]);
                        }
                    double[] d = new double[diff.size()];
                    for (int i = 0; i < d.length; i++) d[i] = diff.get(i);
                    n = d.length;
                    res[k] = wilcoxon(d);
                }
                sb.append(",").append(n);
                for (int k = 0; k < 2; k++) {
                    double[] w = res[k];
                    sb.append(String.format(Locale.ROOT, ",%.1f,%.1f,%s,%s", w[0], w[1], fmtP(w[2]),
                            w[2] < 0.05 ? "yes" : "no"));
                }
                bw.write(sb.toString());
                bw.newLine();
            }
        }
    }

    private static String fmtP(double p) {
        return Double.isNaN(p) ? "NA" : p < 0.0001 ? "<0.0001" : String.format(Locale.ROOT, "%.4f", p);
    }

    /** returns { R+, R-, two-sided p } for the paired differences d (zeros dropped); R+ = sum of ranks of d > 0 */
    static double[] wilcoxon(double[] d) {
        List<Double> nz = new ArrayList<>();
        for (double v : d) if (v != 0 && !Double.isNaN(v)) nz.add(v);
        int n = nz.size();
        if (n == 0) return new double[] { 0, 0, Double.NaN };
        Integer[] order = new Integer[n];
        for (int i = 0; i < n; i++) order[i] = i;
        Arrays.sort(order, (a, b) -> Double.compare(Math.abs(nz.get(a)), Math.abs(nz.get(b))));
        double[] rank = new double[n];
        double tieTerm = 0;
        int i = 0;
        while (i < n) {
            int j = i;
            while (j + 1 < n && Math.abs(nz.get(order[j + 1])) == Math.abs(nz.get(order[i]))) j++;
            double avg = (i + j) / 2.0 + 1;
            for (int k = i; k <= j; k++) rank[order[k]] = avg;
            double t = j - i + 1;
            tieTerm += t * t * t - t;
            i = j + 1;
        }
        double rp = 0, rm = 0;
        for (int k = 0; k < n; k++) if (nz.get(k) > 0) rp += rank[k]; else rm += rank[k];
        double p;
        if (n <= 30) { // exact: distribution of R+ under random signs, using doubled (integer) ranks
            int[] r2 = new int[n];
            int total = 0;
            for (int k = 0; k < n; k++) {
                r2[k] = (int) Math.round(2 * rank[k]);
                total += r2[k];
            }
            double[] cnt = new double[total + 1];
            cnt[0] = 1;
            for (int k = 0; k < n; k++)
                for (int s = total; s >= r2[k]; s--) cnt[s] += cnt[s - r2[k]];
            int obs = (int) Math.round(2 * rp);
            double le = 0, ge = 0, all = Math.pow(2, n);
            for (int s = 0; s <= total; s++) {
                if (s <= obs) le += cnt[s];
                if (s >= obs) ge += cnt[s];
            }
            p = Math.min(1.0, 2 * Math.min(le, ge) / all);
        } else { // normal approximation with tie correction and continuity correction
            double mu = n * (n + 1) / 4.0;
            double var = n * (n + 1.0) * (2 * n + 1) / 24.0 - tieTerm / 48.0;
            double z = (Math.abs(rp - mu) - 0.5) / Math.sqrt(var);
            p = Math.min(1.0, erfc(Math.max(0, z) / Math.sqrt(2)));
        }
        return new double[] { rp, rm, p };
    }

    private static double erfc(double x) { // Numerical Recipes erfcc, relative error < 1.2e-7
        double z = Math.abs(x), t = 1 / (1 + 0.5 * z);
        double r = t * Math.exp(-z * z - 1.26551223 + t * (1.00002368 + t * (0.37409196 + t * (0.09678418
                + t * (-0.18628806 + t * (0.27886807 + t * (-1.13520398 + t * (1.48851587
                + t * (-0.82215223 + t * 0.17087277)))))))));
        return x >= 0 ? r : 2 - r;
    }

    // ---------------------------------------------------------------
    // Fig. 5: AUROC and its standard deviation over the oversampling seeds
    // ---------------------------------------------------------------

    private static void writeFig5(List<EBSmoteEvaluator.Row> rows, Map<String, double[][]> agg, List<String> datasets,
            List<String> main, List<String> clfs, Path path) throws IOException {
        Map<String, List<Double>> byGroup = new LinkedHashMap<>();
        for (EBSmoteEvaluator.Row r : rows)
            byGroup.computeIfAbsent(r.dataset + "|" + r.method + "|" + r.classifier + "|" + r.split, k -> new ArrayList<>())
                    .add(r.m[4]);
        try (BufferedWriter bw = Files.newBufferedWriter(path, StandardCharsets.UTF_8)) {
            bw.write("method,mean_AUROC_pct,mean_std_over_oversampling_seeds,n_groups_with_2plus_seeds");
            bw.newLine();
            for (String m : main) {
                double s = 0;
                int n = 0;
                for (String ds : datasets)
                    for (String c : clfs) {
                        double[][] a = agg.get(ds + "|" + m + "|" + c);
                        if (a != null && !Double.isNaN(a[0][4])) { s += a[0][4]; n++; }
                    }
                double stdSum = 0;
                int g = 0;
                for (Map.Entry<String, List<Double>> e : byGroup.entrySet()) {
                    String[] k = e.getKey().split("\\|");
                    if (!k[1].equals(m) || e.getValue().size() < 2) continue;
                    double mean = 0;
                    for (double v : e.getValue()) mean += v;
                    mean /= e.getValue().size();
                    double var = 0;
                    for (double v : e.getValue()) var += (v - mean) * (v - mean);
                    stdSum += Math.sqrt(var / (e.getValue().size() - 1));
                    g++;
                }
                bw.write(String.format(Locale.ROOT, "%s,%.3f,%s,%d", m, n == 0 ? Double.NaN : s / n,
                        g == 0 ? "NA (use --os-seeds 2 or more)" : String.format(Locale.ROOT, "%.3f", stdSum / g), g));
                bw.newLine();
            }
        }
    }
}
