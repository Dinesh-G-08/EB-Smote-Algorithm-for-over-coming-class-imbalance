import java.util.ArrayList;
import java.util.Collections;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.Random;
public class EBSmoteMulticlass {

    public static class Params {
        public int m = 5;                  
        public double lambda = 3.0;       
        public double r = 1.0;             
        public double expandMinor = 0.3;   
        public double expandMajor = 0.3;   
        public int v = 5, w = 5;          
        public boolean generateMajor = true;   
        public boolean selectBorder = true;    
        public long seed = 42;
    }

    public static class Border {
        public final int[] category;
        public final List<List<Integer>> byClass;     
        public final int[][] counts;                

        Border(int[] category, List<List<Integer>> byClass, int[][] counts) {
            this.category = category;
            this.byClass = byClass;
            this.counts = counts;
        }
    }
    public static Border select(double[][] x, int[] y, int k, int m, double lambda, boolean selectBorder) {
        int n = x.length;
        int[] cat = new int[n];
        List<List<Integer>> by = new ArrayList<>();
        for (int c = 0; c < k; c++) by.add(new ArrayList<>());
        int[][] counts = new int[k][3];
        int mm = Math.max(1, Math.min(m, n - 1));
        int[][] nn = selectBorder ? Knn.query(x, x, mm, Sets.identity(n)) : null;
        for (int i = 0; i < n; i++) {
            int c = selectBorder ? classify(y[i], nn[i], y, mm, lambda) : 1;
            cat[i] = c;
            counts[y[i]][c]++;
            if (c == 1) by.get(y[i]).add(i);
        }
        return new Border(cat, by, counts);
    }

    private static int classify(int cls, int[] nb, int[] y, int m, double lambda) {
        int other = 0;
        for (int j : nb) if (y[j] != cls) other++;
        if (other == m) return 2;                    
        if ((double) m / lambda <= other) return 1; 
        return 0;                                   
    }
    public static class Generated {
        public final List<double[]> x = new ArrayList<>();
        public final List<Integer> y = new ArrayList<>();
        public final int[] perClass;
        public final StringBuilder note = new StringBuilder();

        Generated(int k) {
            perClass = new int[k];
        }

        void add(double[] f, int c) {
            x.add(f);
            y.add(c);
            perClass[c]++;
        }
    }

    public static Generated generate(double[][] x, int[] y, int k, Border b, Params p) {
        if (p.expandMinor < 0 || p.expandMinor > 1 || p.expandMajor < 0 || p.expandMajor > 1)
            throw new IllegalArgumentException("Expand parameters must be between 0 and 1");
        if (p.r <= 0) throw new IllegalArgumentException("r must be > 0");
        Generated out = new Generated(k);
        int n = x.length;
        int[] size = new int[k];
        for (int c : y) size[c]++;
        int major = 0;
        for (int c = 1; c < k; c++) if (size[c] > size[major]) major = c;
        Random rnd = new Random(p.seed);
        int genMajor = 0;
        if (p.generateMajor) {
            List<Integer> seeds = seedsOf(major, b, y, n, out.note, false);
            int[] enemies = enemyPool(major, b, y, n, out.note);
            if (!seeds.isEmpty() && enemies.length > 0) {
                double[][] bx = rows(x, seeds), ex = rows(x, enemies);
                int[][] nnE = Knn.query(bx, ex, p.v, null);
                for (int i = 0; i < seeds.size(); i++) {
                    double[] ti = bx[i];
                    int pj = enemies[nnE[i][rnd.nextInt(nnE[i].length)]];
                    int[] nnS = Knn.query(new double[][] { x[pj] }, bx, p.w, null)[0];
                    double[] tk = bx[nnS[rnd.nextInt(nnS.length)]];
                    double phi = rnd.nextDouble();
                    double[] a = new double[ti.length];
                    for (int d = 0; d < a.length; d++)
                        a[d] = (1 - p.expandMajor) * (phi * ti[d] + (1 - phi) * tk[d]) + p.expandMajor * x[pj][d];
                    out.add(a, major);
                    genMajor++;
                }
            }
        }
        long target = Math.round(p.r * (size[major] + genMajor));
        for (int c = 0; c < k; c++) {
            if (c == major) continue;
            long need = target - size[c];
            if (need <= 0) continue;
            List<Integer> seeds = seedsOf(c, b, y, n, out.note, true);
            int[] enemies = enemyPool(c, b, y, n, out.note);
            if (seeds.isEmpty() || enemies.length == 0) continue;
            double[][] sx = rows(x, seeds), ex = rows(x, enemies);
            int[][] nnE = Knn.query(sx, ex, p.v, null);
            Map<Integer, int[]> sameOfEnemy = new HashMap<>();
            int bc = seeds.size();
            long base = need / bc;
            int rem = (int) (need % bc);
            List<Integer> order = new ArrayList<>();
            for (int i = 0; i < bc; i++) order.add(i);
            Collections.shuffle(order, rnd);
            boolean[] extra = new boolean[bc];
            for (int i = 0; i < rem; i++) extra[order.get(i)] = true;
            for (int i = 0; i < bc; i++) {
                int gnum = (int) base + (extra[i] ? 1 : 0);
                if (gnum == 0) continue;
                double[] pi = sx[i];
                for (int e : chooseNeighbours(nnE[i], gnum, rnd)) {
                    double[] tj = ex[e];
                    int[] same = sameOfEnemy.computeIfAbsent(e, key -> Knn.query(new double[][] { tj }, sx, p.w, null)[0]);
                    double[] pk = sx[same[rnd.nextInt(same.length)]];
                    double phi = rnd.nextDouble();
                    double[] g = new double[pi.length];
                    for (int d = 0; d < g.length; d++)
                        g[d] = (1 - p.expandMinor) * (phi * pi[d] + (1 - phi) * pk[d]) + p.expandMinor * tj[d];
                    out.add(g, c);
                }
            }
        }
        return out;
    }
    private static List<Integer> seedsOf(int c, Border b, int[] y, int n, StringBuilder note, boolean minority) {
        List<Integer> s = b.byClass.get(c);
        if (!s.isEmpty()) return s;
        List<Integer> alt = new ArrayList<>();
        for (int i = 0; i < n; i++) if (y[i] == c && b.category[i] != 2) alt.add(i);
        if (alt.isEmpty()) for (int i = 0; i < n; i++) if (y[i] == c) alt.add(i);
        note.append("class ").append(c).append(": no border sample, using ").append(alt.size()).append(" other samples; ");
        return alt;
    }
    private static int[] enemyPool(int c, Border b, int[] y, int n, StringBuilder note) {
        List<Integer> l = new ArrayList<>();
        for (int i = 0; i < n; i++) if (y[i] != c && b.category[i] == 1) l.add(i);
        if (l.isEmpty()) {
            for (int i = 0; i < n; i++) if (y[i] != c) l.add(i);
            note.append("class ").append(c).append(": no border sample of other classes, using all; ");
        }
        int[] a = new int[l.size()];
        for (int i = 0; i < a.length; i++) a[i] = l.get(i);
        return a;
    }

    private static double[][] rows(double[][] x, List<Integer> idx) {
        double[][] r = new double[idx.size()][];
        for (int i = 0; i < r.length; i++) r[i] = x[idx.get(i)];
        return r;
    }

    private static double[][] rows(double[][] x, int[] idx) {
        double[][] r = new double[idx.length][];
        for (int i = 0; i < r.length; i++) r[i] = x[idx[i]];
        return r;
    }
    private static List<Integer> chooseNeighbours(int[] nn, int gnum, Random rnd) {
        List<Integer> out = new ArrayList<>(gnum);
        int full = gnum / nn.length;
        for (int c = 0; c < full; c++) for (int v : nn) out.add(v);
        int rest = gnum % nn.length;
        if (rest > 0) {
            List<Integer> sh = new ArrayList<>();
            for (int v : nn) sh.add(v);
            Collections.shuffle(sh, rnd);
            out.addAll(sh.subList(0, rest));
        }
        return out;
    }
}
final class McResampled {
    final double[][] x;
    final int[] y;
    final int[] syn;      

    McResampled(double[][] x, int[] y, int[] syn) {
        this.x = x;
        this.y = y;
        this.syn = syn;
    }

    static McResampled none(double[][] x, int[] y, int k) {
        return new McResampled(x, y, new int[k]);
    }

    static McResampled add(double[][] x, int[] y, List<double[]> nx, List<Integer> ny, int k) {
        int n = x.length;
        double[][] ox = new double[n + nx.size()][];
        int[] oy = new int[ox.length];
        System.arraycopy(x, 0, ox, 0, n);
        System.arraycopy(y, 0, oy, 0, n);
        int[] syn = new int[k];
        for (int i = 0; i < nx.size(); i++) {
            ox[n + i] = nx.get(i);
            oy[n + i] = ny.get(i);
            syn[ny.get(i)]++;
        }
        return new McResampled(ox, oy, syn);
    }

    int total() {
        int s = 0;
        for (int v : syn) s += v;
        return s;
    }
}
