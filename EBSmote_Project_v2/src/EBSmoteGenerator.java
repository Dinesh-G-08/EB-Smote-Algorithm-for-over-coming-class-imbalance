import java.util.ArrayList;
import java.util.Collections;
import java.util.List;
import java.util.PriorityQueue;
import java.util.Random;
import java.util.concurrent.ForkJoinPool;
import java.util.stream.IntStream;
public class EBSmoteGenerator {

    public static class Params {
        public double r = 1.0;
        public double expandA = 0.3;
        public double expandB = 0.3;
        public int vA = 5, wA = 5, vB = 5, wB = 5;
        public boolean generateMajority = true;
        public boolean generateMinority = true; 
        public long seed = 42;
    }

    public static class GenerationResult {
        public final List<double[]> newMinority;
        public final List<double[]> newMajority;
        public final String note; 

        GenerationResult(List<double[]> min, List<double[]> maj, String note) {
            this.newMinority = min;
            this.newMajority = maj;
            this.note = note;
        }
    }

    public static GenerationResult generate(
            List<EBSmoteBorderSelector.Sample> borderMinority,
            List<EBSmoteBorderSelector.Sample> borderMajority,
            int alpha, int beta, Params p, ForkJoinPool pool) {

        if (p.expandA < 0 || p.expandA > 1 || p.expandB < 0 || p.expandB > 1)
            throw new IllegalArgumentException("expandA / expandB must be between 0 and 1");
        if (p.r <= 0)
            throw new IllegalArgumentException("r must be > 0");

        List<double[]> bMin = new ArrayList<>();
        List<double[]> bMaj = new ArrayList<>();
        for (EBSmoteBorderSelector.Sample s : borderMinority)
            bMin.add(s.features);
        for (EBSmoteBorderSelector.Sample s : borderMajority)
            bMaj.add(s.features);
        int bAlpha = bMin.size();
        int bBeta = bMaj.size();

        List<double[]> newMin = new ArrayList<>();
        List<double[]> newMaj = new ArrayList<>();

        if (bAlpha == 0 || bBeta == 0) {
            return new GenerationResult(newMin, newMaj,
                    "no synthetic samples: need at least one border minority AND one border majority sample (have "
                            + bAlpha + " / " + bBeta + "). Try a larger --lambda or --alpha/--beta.");
        }

        Random rnd = new Random(p.seed);
        int[][] minToMajV = knnTable(bMin, bMaj, p.vA, pool);
        int[][] majToMinW = knnTable(bMaj, bMin, p.wA, pool);
        if (p.generateMajority) {
            int[][] majToMinV = knnTable(bMaj, bMin, p.vB, pool); 
            int[][] minToMajW = knnTable(bMin, bMaj, p.wB, pool); 
            for (int i = 0; i < bBeta; i++) {
                double[] ti = bMaj.get(i);
                int j = pick(majToMinV[i], rnd);
                double[] pj = bMin.get(j);
                int k = pick(minToMajW[j], rnd);
                double[] tk = bMaj.get(k);
                double phi = rnd.nextDouble();
                double[] a = new double[ti.length];
                for (int d = 0; d < a.length; d++)
                    a[d] = (1 - p.expandB) * (phi * ti[d] + (1 - phi) * tk[d]) + p.expandB * pj[d];
                newMaj.add(a);
            }
        }
        int majAfter = beta + (p.generateMajority ? bBeta : 0);
        long total = Math.round(p.r * majAfter) - alpha; 
        String note = "";
        if (!p.generateMinority) {
            note = "synthetic minority samples switched off";
        } else if (total <= 0) {
            note = "no synthetic minority needed (minority already >= r * majority)";
        } else {
            long base = total / bAlpha;
            int rem = (int) (total % bAlpha);
            List<Integer> order = new ArrayList<>();
            for (int i = 0; i < bAlpha; i++)
                order.add(i);
            Collections.shuffle(order, rnd);
            boolean[] extra = new boolean[bAlpha];
            for (int i = 0; i < rem; i++)
                extra[order.get(i)] = true;

            for (int i = 0; i < bAlpha; i++) {
                int gnum = (int) base + (extra[i] ? 1 : 0);
                if (gnum == 0)
                    continue;
                double[] pi = bMin.get(i);
                for (int jIdx : chooseNeighbours(minToMajV[i], gnum, rnd)) {
                    double[] tj = bMaj.get(jIdx);
                    int k = pick(majToMinW[jIdx], rnd);
                    double[] pk = bMin.get(k);
                    double phi = rnd.nextDouble();
                    double[] g = new double[pi.length];
                    for (int d = 0; d < g.length; d++)
                        g[d] = (1 - p.expandA) * (phi * pi[d] + (1 - phi) * pk[d]) + p.expandA * tj[d];
                    newMin.add(g);
                }
            }
        }
        return new GenerationResult(newMin, newMaj, note);
    }
    private static int pick(int[] arr, Random rnd) {
        return arr[rnd.nextInt(arr.length)];
    }
    private static List<Integer> chooseNeighbours(int[] nn, int gnum, Random rnd) {
        List<Integer> out = new ArrayList<>(gnum);
        int full = gnum / nn.length;
        for (int c = 0; c < full; c++)
            for (int x : nn)
                out.add(x);
        int rest = gnum % nn.length;
        if (rest > 0) {
            List<Integer> shuffled = new ArrayList<>();
            for (int x : nn)
                shuffled.add(x);
            Collections.shuffle(shuffled, rnd);
            out.addAll(shuffled.subList(0, rest));
        }
        return out;
    }
    static int[][] knnTable(List<double[]> queries, List<double[]> set, int k, ForkJoinPool pool) {
        int kk = Math.max(1, Math.min(k, set.size()));
        int[][] table = new int[queries.size()][];
        try {
            pool.submit(() -> IntStream.range(0, queries.size()).parallel()
                    .forEach(i -> table[i] = nearest(queries.get(i), set, kk))).get();
        } catch (Exception e) {
            throw new RuntimeException("Neighbour search failed", e);
        }
        return table;
    }

    private static int[] nearest(double[] q, List<double[]> set, int k) {
        PriorityQueue<double[]> heap = new PriorityQueue<>(k + 1, (a, b) -> {
            int c = Double.compare(b[0], a[0]);
            return c != 0 ? c : Double.compare(b[1], a[1]);
        });
        for (int i = 0; i < set.size(); i++) {
            double[] s = set.get(i);
            double d = 0;
            for (int x = 0; x < q.length; x++) {
                double diff = q[x] - s[x];
                d += diff * diff;
            }
            if (heap.size() < k)
                heap.add(new double[] { d, i });
            else if (d < heap.peek()[0]) {
                heap.poll();
                heap.add(new double[] { d, i });
            }
        }
        double[][] arr = heap.toArray(new double[0][]);
        java.util.Arrays.sort(arr, (a, b) -> {
            int c = Double.compare(a[0], b[0]);
            return c != 0 ? c : Double.compare(a[1], b[1]);
        });
        int[] out = new int[arr.length];
        for (int i = 0; i < arr.length; i++)
            out[i] = (int) arr[i][1];
        return out;
    }
}
