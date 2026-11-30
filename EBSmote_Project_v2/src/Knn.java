/** Brute-force k nearest neighbours (Euclidean). Single-threaded: callers already run in parallel tasks. */
final class Knn {

    private Knn() {
    }

    /**
     * For every query row: indices (into ref) of its k nearest rows, nearest first.
     * self[i] >= 0 excludes that ref index (used when the query itself is part of ref); self may be null.
     * k is clamped to the number of available rows.
     */
    static int[][] query(double[][] q, double[][] ref, int k, int[] self) {
        int[][] out = new int[q.length][];
        for (int i = 0; i < q.length; i++) {
            int skip = self == null ? -1 : self[i];
            int avail = ref.length - (skip >= 0 ? 1 : 0);
            int kk = Math.max(0, Math.min(k, avail));
            double[] bd = new double[kk];
            int[] bi = new int[kk];
            int cnt = 0;
            double[] a = q[i];
            for (int j = 0; j < ref.length; j++) {
                if (j == skip) continue;
                double[] b = ref[j];
                double d = 0;
                for (int t = 0; t < a.length; t++) {
                    double df = a[t] - b[t];
                    d += df * df;
                }
                if (cnt < kk) {
                    int p = cnt++;
                    while (p > 0 && bd[p - 1] > d) {
                        bd[p] = bd[p - 1];
                        bi[p] = bi[p - 1];
                        p--;
                    }
                    bd[p] = d;
                    bi[p] = j;
                } else if (kk > 0 && d < bd[kk - 1]) {
                    int p = kk - 1;
                    while (p > 0 && bd[p - 1] > d) {
                        bd[p] = bd[p - 1];
                        bi[p] = bi[p - 1];
                        p--;
                    }
                    bd[p] = d;
                    bi[p] = j;
                }
            }
            out[i] = bi;
        }
        return out;
    }
}
