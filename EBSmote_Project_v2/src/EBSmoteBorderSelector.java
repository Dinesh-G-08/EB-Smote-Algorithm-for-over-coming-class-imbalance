import java.io.BufferedReader;
import java.io.BufferedWriter;
import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Comparator;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.PriorityQueue;
import java.util.concurrent.ForkJoinPool;
import java.util.stream.IntStream;
public class EBSmoteBorderSelector {
    public static class Sample {
        final double[] features;
        final int label; 
        final int index; 

        public Sample(double[] features, int label, int index) {
            this.features = features;
            this.label = label;
            this.index = index;
        }
    }
    public static class BorderSelectionResult {
        public final List<Sample> borderMinority;
        public final List<Sample> borderMajority;

        public BorderSelectionResult(List<Sample> borderMinority, List<Sample> borderMajority) {
            this.borderMinority = borderMinority;
            this.borderMajority = borderMajority;
        }
    }

    private enum Classification {
        OUTLIER, BORDER, SAFE
    }
    public static BorderSelectionResult selectBorderSamples(
            List<double[]> minority,
            List<double[]> majority,
            int mAlpha,
            int mBeta,
            double lambda) {
        return selectBorderSamples(minority, majority, mAlpha, mBeta, lambda, ForkJoinPool.commonPool());
    }

    public static BorderSelectionResult selectBorderSamples(
            List<double[]> minority,
            List<double[]> majority,
            int mAlpha,
            int mBeta,
            double lambda,
            ForkJoinPool pool) {

        if (lambda <= 0) {
            throw new IllegalArgumentException("lambda must be > 0");
        }
        List<Sample> W = new ArrayList<>(minority.size() + majority.size());
        int idx = 0;
        for (double[] f : minority)
            W.add(new Sample(f, 1, idx++));
        for (double[] f : majority)
            W.add(new Sample(f, 0, idx++));

        int n = W.size();
        if (mAlpha >= n || mBeta >= n) {
            throw new IllegalArgumentException(
                    "mAlpha/mBeta must be smaller than the total dataset size (" + n + ")");
        }
        boolean[] isBorder = new boolean[n];
        try {
            pool.submit(() -> IntStream.range(0, n).parallel().forEach(i -> {
                Sample s = W.get(i);
                int m = (s.label == 1) ? mAlpha : mBeta;
                int opposite = (s.label == 1) ? 0 : 1;
                int[] nn = kNearestNeighbors(s, W, m);
                int cnt = 0;
                for (int j : nn) {
                    if (W.get(j).label == opposite)
                        cnt++;
                }
                isBorder[i] = classify(cnt, m, lambda) == Classification.BORDER;
            })).get();
        } catch (Exception e) {
            throw new RuntimeException("Border selection failed", e);
        }

        List<Sample> borderMinority = new ArrayList<>();
        List<Sample> borderMajority = new ArrayList<>();
        for (int i = 0; i < n; i++) {
            if (!isBorder[i])
                continue;
            Sample s = W.get(i);
            if (s.label == 1)
                borderMinority.add(s);
            else
                borderMajority.add(s);
        }
        return new BorderSelectionResult(borderMinority, borderMajority);
    }

    private static Classification classify(int n, int m, double lambda) {
        if (n == m) {
            return Classification.OUTLIER;
        } else if (m / lambda <= n && n < m) {
            return Classification.BORDER;
        } else {
            return Classification.SAFE;
        }
    }
    private static int[] kNearestNeighbors(Sample query, List<Sample> W, int k) {
        PriorityQueue<double[]> heap = new PriorityQueue<>(k + 1, (a, b) -> {
            int c = Double.compare(b[0], a[0]);
            return c != 0 ? c : Double.compare(b[1], a[1]);
        });
        for (int i = 0; i < W.size(); i++) {
            Sample s = W.get(i);
            if (s.index == query.index)
                continue;
            double d = squaredDistance(query.features, s.features);
            if (heap.size() < k) {
                heap.add(new double[] { d, i });
            } else {
                double[] top = heap.peek();
                if (d < top[0]) { 
                    heap.poll();
                    heap.add(new double[] { d, i });
                }
            }
        }
        int[] out = new int[heap.size()];
        int p = 0;
        for (double[] e : heap)
            out[p++] = (int) e[1];
        return out;
    }

    private static double squaredDistance(double[] a, double[] b) {
        double sum = 0.0;
        for (int i = 0; i < a.length; i++) {
            double diff = a[i] - b[i];
            sum += diff * diff;
        }
        return sum; // monotonic with Euclidean distance -> same neighbour ranking
    }
    static List<String[]> readRows(Path csv, boolean hasHeader) throws IOException {
        List<String[]> rows = new ArrayList<>();
        try (BufferedReader br = Files.newBufferedReader(csv, StandardCharsets.UTF_8)) {
            String line;
            boolean first = true;
            while ((line = br.readLine()) != null) {
                if (first) {
                    first = false;
                    line = stripBom(line);
                    if (hasHeader)
                        continue;
                }
                if (line.isBlank())
                    continue;
                rows.add(line.split(","));
            }
        }
        return rows;
    }

    private static String stripBom(String s) {
        return (!s.isEmpty() && s.charAt(0) == '\uFEFF') ? s.substring(1) : s;
    }
    static String detectMinorityLabel(List<String[]> rows) {
        Map<String, Integer> counts = new LinkedHashMap<>();
        for (String[] r : rows)
            counts.merge(r[r.length - 1].trim(), 1, Integer::sum);
        String best = null;
        for (Map.Entry<String, Integer> e : counts.entrySet())
            if (best == null || e.getValue() < counts.get(best))
                best = e.getKey();
        return best;
    }

    public static void writeCsv(List<Sample> samples, Path path, int featureCount) throws IOException {
        try (BufferedWriter bw = Files.newBufferedWriter(path, StandardCharsets.UTF_8)) {
            StringBuilder header = new StringBuilder();
            for (int i = 0; i < featureCount; i++)
                header.append("f").append(i).append(",");
            header.append("label");
            bw.write(header.toString());
            bw.newLine();
            for (Sample s : samples) {
                StringBuilder line = new StringBuilder();
                for (double v : s.features)
                    line.append(v).append(",");
                line.append(s.label);
                bw.write(line.toString());
                bw.newLine();
            }
        }
    }
}
