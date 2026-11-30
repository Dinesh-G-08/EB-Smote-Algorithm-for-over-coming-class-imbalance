import java.io.BufferedWriter;
import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardCopyOption;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;

/**
 * Builds the multiclass result tables from mc_detailed.csv / mc_per_class_recall.csv. Every table is a separate
 * file in <out>/tables (one file per table AND data set):
 *
 *   MC_Table_1_dataset_description.csv
 *   MC_Table_2_mean_performance_<data set>.csv   mean (%) per metric / method / classifier (+ average)
 *   MC_Table_3_average_rank_<data set>.csv       average rank (1 = best) over the splits, per metric
 *   MC_Table_4_wilcoxon_<data set>.csv           MC-EB-SMOTE against every other method (paired over split x classifier)
 *   MC_Table_5_per_class_recall_<data set>.csv   recall of every single class (%), the minority classes in particular
 *   MC_Table_6_ablation_<data set>.csv           MC-EB-SMOTE and its ablation variants
 *   MC_Table_7_summary_mean_std_<data set>.csv   mean and standard deviation over the splits per method x classifier
 */
final class McReports {

    private McReports() {
    }

    private static final String[] CLF = { "dt", "svm", "ann" };
    private static final int[] WILCOXON_METRICS = { 0, 4, 5, 6 };  // MacroTypeI, GMean, MacroAUPRC, MacroAUROC

    private static List<McEvaluator.Row> read(Path f) throws IOException {
        List<McEvaluator.Row> out = new ArrayList<>();
        boolean first = true;
        for (String l : Files.readAllLines(f, StandardCharsets.UTF_8)) {
            if (first) { first = false; continue; }
            if (l.isBlank()) continue;
            String[] p = l.split(",", -1);
            if (p.length < 18) continue;
            McEvaluator.Row r = new McEvaluator.Row();
            r.dataset = p[0];
            r.method = p[1];
            r.classifier = p[2];
            r.split = Integer.parseInt(p[3]);
            r.osSeed = Integer.parseInt(p[4]);
            r.trainRows = Integer.parseInt(p[5]);
            r.synTotal = Integer.parseInt(p[6]);
            r.synPerClass = p[7];
            for (int j = 0; j < r.m.length; j++) r.m[j] = Double.parseDouble(p[8 + j]);
            r.osParams = p[16];
            r.clfParams = p[17];
            out.add(r);
        }
        return out;
    }

    static void generate(EBSmote.Config cfg) throws IOException {
        Path dir = cfg.outDir;
        Path det = dir.resolve(McEvaluator.DETAILED);
        if (!Files.exists(det)) {
            System.err.println("No " + McEvaluator.DETAILED + " in " + dir + " - nothing to report.");
            return;
        }
        List<McEvaluator.Row> rows = read(det);
        if (rows.isEmpty()) return;
        Path tdir = dir.resolve("tables");
        Files.createDirectories(tdir);
        if (Files.exists(dir.resolve(McEvaluator.DESCRIPTION)))
            Files.copy(dir.resolve(McEvaluator.DESCRIPTION), tdir.resolve("MC_Table_1_dataset_description.csv"), StandardCopyOption.REPLACE_EXISTING);

        List<String> datasets = new ArrayList<>(), methods = new ArrayList<>(), clfs = new ArrayList<>();
        for (McEvaluator.Row r : rows) {
            if (!datasets.contains(r.dataset)) datasets.add(r.dataset);
            if (!methods.contains(r.method)) methods.add(r.method);
            if (!clfs.contains(r.classifier)) clfs.add(r.classifier);
        }
        clfs.sort((a, b) -> Integer.compare(idx(CLF, a), idx(CLF, b)));
        List<String> main = present(McOversamplers.MAIN, methods);
        List<String> abl = present(McOversamplers.ABLATION, methods);
        List<String> ordered = new ArrayList<>(main);
        for (String m : methods) if (!ordered.contains(m)) ordered.add(m);

        for (String ds : datasets) {
            // unit value = mean over the oversampling seeds of one (method, classifier, split)
            Map<String, double[]> unit = new LinkedHashMap<>();
            Map<String, Integer> cnt = new LinkedHashMap<>();
            for (McEvaluator.Row r : rows) {
                if (!r.dataset.equals(ds)) continue;
                String key = r.method + "|" + r.classifier + "|" + r.split;
                double[] u = unit.computeIfAbsent(key, k -> new double[McMetrics.NAMES.length]);
                for (int j = 0; j < u.length; j++) u[j] += r.m[j];
                cnt.merge(key, 1, Integer::sum);
            }
            for (Map.Entry<String, double[]> e : unit.entrySet())
                for (int j = 0; j < e.getValue().length; j++) e.getValue()[j] /= cnt.get(e.getKey());
            int nSplits = 0;
            for (McEvaluator.Row r : rows) if (r.dataset.equals(ds)) nSplits = Math.max(nSplits, r.split + 1);

            writeMean(tdir.resolve("MC_Table_2_mean_performance_" + ds + ".csv"), ordered, clfs, unit, nSplits);
            if (main.size() >= 2) {
                writeRank(tdir.resolve("MC_Table_3_average_rank_" + ds + ".csv"), main, clfs, unit, nSplits);
                if (main.contains("mc-ebsmote")) writeWilcoxon(tdir.resolve("MC_Table_4_wilcoxon_" + ds + ".csv"), main, clfs, unit, nSplits);
            }
            writePerClass(tdir.resolve("MC_Table_5_per_class_recall_" + ds + ".csv"), dir.resolve(McEvaluator.PERCLASS), ds, ordered, clfs);
            if (abl.size() >= 2 && abl.contains("mc-ebsmote"))
                writeMean(tdir.resolve("MC_Table_6_ablation_" + ds + ".csv"), abl, clfs, unit, nSplits);
            writeSummary(tdir.resolve("MC_Table_7_summary_mean_std_" + ds + ".csv"), ordered, clfs, unit, nSplits);
        }
        System.out.println("\nMulticlass tables written to " + tdir.toAbsolutePath() + ":");
        try (java.util.stream.Stream<Path> st = Files.list(tdir)) {
            st.sorted().forEach(p -> System.out.println("  " + p.getFileName()));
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

    private static double splitMean(Map<String, double[]> unit, String m, String c, int j, int nSplits) {
        double s = 0;
        int n = 0;
        for (int sp = 0; sp < nSplits; sp++) {
            double[] u = unit.get(m + "|" + c + "|" + sp);
            if (u != null && !Double.isNaN(u[j])) { s += u[j]; n++; }
        }
        return n == 0 ? Double.NaN : s / n;
    }

    private static char panel(int j) {
        return (char) ('A' + j);
    }

    private static String head(List<String> clfs) {
        StringBuilder h = new StringBuilder("panel,metric,method");
        for (String c : clfs) h.append(',').append(c.toUpperCase());
        return h.append(",Average").toString();
    }

    private static void writeMean(Path p, List<String> methods, List<String> clfs, Map<String, double[]> unit, int nSplits) throws IOException {
        try (BufferedWriter bw = Files.newBufferedWriter(p, StandardCharsets.UTF_8)) {
            bw.write(head(clfs) + "\n");
            for (int j = 0; j < McMetrics.NAMES.length; j++)
                for (String m : methods) {
                    StringBuilder sb = new StringBuilder(panel(j) + "," + McMetrics.NAMES[j] + "," + m);
                    double tot = 0;
                    int n = 0;
                    for (String c : clfs) {
                        double v = splitMean(unit, m, c, j, nSplits);
                        sb.append(String.format(Locale.ROOT, ",%.3f", v));
                        if (!Double.isNaN(v)) { tot += v; n++; }
                    }
                    sb.append(String.format(Locale.ROOT, ",%.3f", n == 0 ? Double.NaN : tot / n));
                    bw.write(sb + "\n");
                }
        }
    }

    private static void writeSummary(Path p, List<String> methods, List<String> clfs, Map<String, double[]> unit, int nSplits) throws IOException {
        try (BufferedWriter bw = Files.newBufferedWriter(p, StandardCharsets.UTF_8)) {
            StringBuilder h = new StringBuilder("method,classifier,splits");
            for (String nme : McMetrics.NAMES) h.append(',').append(nme).append("_mean,").append(nme).append("_std");
            bw.write(h + "\n");
            for (String m : methods)
                for (String c : clfs) {
                    StringBuilder sb = new StringBuilder(m + "," + c + "," + nSplits);
                    for (int j = 0; j < McMetrics.NAMES.length; j++) {
                        double mean = splitMean(unit, m, c, j, nSplits), var = 0;
                        for (int sp = 0; sp < nSplits; sp++) {
                            double[] u = unit.get(m + "|" + c + "|" + sp);
                            if (u != null) var += (u[j] - mean) * (u[j] - mean);
                        }
                        sb.append(String.format(Locale.ROOT, ",%.4f,%.4f", mean, nSplits > 1 ? Math.sqrt(var / (nSplits - 1)) : 0.0));
                    }
                    bw.write(sb + "\n");
                }
        }
    }

    private static void writeRank(Path p, List<String> group, List<String> clfs, Map<String, double[]> unit, int nSplits) throws IOException {
        try (BufferedWriter bw = Files.newBufferedWriter(p, StandardCharsets.UTF_8)) {
            bw.write(head(clfs) + "\n");
            for (int j = 0; j < McMetrics.NAMES.length; j++) {
                double[][] rk = new double[group.size()][clfs.size()];
                for (int ci = 0; ci < clfs.size(); ci++) {
                    int used = 0;
                    for (int sp = 0; sp < nSplits; sp++) {
                        double[] v = new double[group.size()];
                        boolean ok = true;
                        for (int m = 0; m < v.length; m++) {
                            double[] u = unit.get(group.get(m) + "|" + clfs.get(ci) + "|" + sp);
                            if (u == null) ok = false; else v[m] = u[j];
                        }
                        if (!ok) continue;
                        used++;
                        for (int m = 0; m < v.length; m++) rk[m][ci] += rankOf(v, m);
                    }
                    for (int m = 0; m < group.size(); m++) rk[m][ci] = used == 0 ? Double.NaN : rk[m][ci] / used;
                }
                for (int m = 0; m < group.size(); m++) {
                    StringBuilder sb = new StringBuilder(panel(j) + "," + McMetrics.NAMES[j] + "," + group.get(m));
                    double tot = 0;
                    for (int ci = 0; ci < clfs.size(); ci++) {
                        sb.append(String.format(Locale.ROOT, ",%.3f", rk[m][ci]));
                        tot += rk[m][ci];
                    }
                    sb.append(String.format(Locale.ROOT, ",%.3f", tot / clfs.size()));
                    bw.write(sb + "\n");
                }
            }
        }
    }

    /** rank of element m (1 = highest value; values equal within 1e-9 share the mean rank) */
    static double rankOf(double[] v, int m) {
        double rank = 1;
        int ties = 0;
        for (int o = 0; o < v.length; o++) {
            if (o == m) continue;
            if (Math.abs(v[o] - v[m]) <= 1e-9) ties++;
            else if (v[o] > v[m]) rank++;
        }
        return rank + ties / 2.0;
    }

    private static void writeWilcoxon(Path p, List<String> main, List<String> clfs, Map<String, double[]> unit, int nSplits) throws IOException {
        try (BufferedWriter bw = Files.newBufferedWriter(p, StandardCharsets.UTF_8)) {
            StringBuilder h = new StringBuilder("comparison,n_pairs");
            for (int j : WILCOXON_METRICS)
                h.append(',').append(McMetrics.NAMES[j]).append("_Rplus,").append(McMetrics.NAMES[j]).append("_Rminus,")
                        .append(McMetrics.NAMES[j]).append("_p,").append(McMetrics.NAMES[j]).append("_significant");
            bw.write(h + "\n");
            for (String other : main) {
                if (other.equals("mc-ebsmote")) continue;
                StringBuilder sb = new StringBuilder("mc-ebsmote vs " + other);
                StringBuilder tail = new StringBuilder();
                int n = 0;
                for (int j : WILCOXON_METRICS) {
                    List<Double> diff = new ArrayList<>();
                    for (String c : clfs)
                        for (int sp = 0; sp < nSplits; sp++) {
                            double[] a = unit.get("mc-ebsmote|" + c + "|" + sp), b = unit.get(other + "|" + c + "|" + sp);
                            if (a != null && b != null) diff.add(a[j] - b[j]);
                        }
                    double[] d = new double[diff.size()];
                    for (int i = 0; i < d.length; i++) d[i] = diff.get(i);
                    n = d.length;
                    double[] w = Reports.wilcoxon(d);
                    tail.append(String.format(Locale.ROOT, ",%.1f,%.1f,%s,%s", w[0], w[1],
                            Double.isNaN(w[2]) ? "NA" : w[2] < 0.0001 ? "<0.0001" : String.format(Locale.ROOT, "%.4f", w[2]),
                            w[2] < 0.05 ? "yes" : "no"));
                }
                bw.write(sb.append(',').append(n).append(tail) + "\n");
            }
        }
    }

    private static void writePerClass(Path out, Path perClassFile, String ds, List<String> methods, List<String> clfs) throws IOException {
        if (!Files.exists(perClassFile)) return;
        // key: method|clf|classId -> [sum, count]
        Map<String, double[]> acc = new LinkedHashMap<>();
        Map<Integer, String> label = new LinkedHashMap<>();
        boolean first = true;
        for (String l : Files.readAllLines(perClassFile, StandardCharsets.UTF_8)) {
            if (first) { first = false; continue; }
            if (l.isBlank()) continue;
            String[] p = l.split(",", -1);
            if (!p[0].equals(ds)) continue;
            int cls = Integer.parseInt(p[5]);
            label.put(cls, p[6] + " (" + p[7] + ")");
            double[] a = acc.computeIfAbsent(p[1] + "|" + p[2] + "|" + cls, k -> new double[2]);
            a[0] += Double.parseDouble(p[8]);
            a[1]++;
        }
        try (BufferedWriter bw = Files.newBufferedWriter(out, StandardCharsets.UTF_8)) {
            StringBuilder h = new StringBuilder("method,classifier");
            for (Map.Entry<Integer, String> e : label.entrySet()) h.append(',').append("recall_" + e.getValue().replace(',', ' '));
            h.append(",macro_recall");
            bw.write(h + "\n");
            for (String m : methods) {
                List<String> cl = new ArrayList<>(clfs);
                cl.add("average");
                for (String c : cl) {
                    StringBuilder sb = new StringBuilder(m + "," + c);
                    double tot = 0;
                    for (int cls : label.keySet()) {
                        double v;
                        if (c.equals("average")) {
                            double s = 0;
                            int n = 0;
                            for (String cc : clfs) {
                                double[] a = acc.get(m + "|" + cc + "|" + cls);
                                if (a != null) { s += a[0] / a[1]; n++; }
                            }
                            v = n == 0 ? Double.NaN : s / n;
                        } else {
                            double[] a = acc.get(m + "|" + c + "|" + cls);
                            v = a == null ? Double.NaN : a[0] / a[1];
                        }
                        tot += v;
                        sb.append(String.format(Locale.ROOT, ",%.2f", v));
                    }
                    sb.append(String.format(Locale.ROOT, ",%.2f", tot / label.size()));
                    bw.write(sb + "\n");
                }
            }
        }
    }
}
