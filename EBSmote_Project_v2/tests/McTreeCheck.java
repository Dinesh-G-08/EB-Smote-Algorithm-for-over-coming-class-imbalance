import java.io.BufferedReader;
import java.io.InputStreamReader;
import java.util.Locale;

/** Input: maxDepth minSplit K nTrain nTest d, then nTrain lines "label f1..fd", then nTest lines "f1..fd". Output: class probabilities of the test rows. */
public class McTreeCheck {
    public static void main(String[] a) throws Exception {
        BufferedReader br = new BufferedReader(new InputStreamReader(System.in));
        String[] h = br.readLine().trim().split("\\s+");
        int depth = Integer.parseInt(h[0]), split = Integer.parseInt(h[1]), k = Integer.parseInt(h[2]), nt = Integer.parseInt(h[3]), ne = Integer.parseInt(h[4]), d = Integer.parseInt(h[5]);
        double[][] x = new double[nt][d], q = new double[ne][d];
        int[] y = new int[nt];
        for (int i = 0; i < nt; i++) { String[] p = br.readLine().trim().split("\\s+"); y[i] = Integer.parseInt(p[0]); for (int f = 0; f < d; f++) x[i][f] = Double.parseDouble(p[f + 1]); }
        for (int i = 0; i < ne; i++) { String[] p = br.readLine().trim().split("\\s+"); for (int f = 0; f < d; f++) q[i][f] = Double.parseDouble(p[f]); }
        McTree t = new McTree(depth, split);
        t.fit(x, y, k);
        for (double[] row : t.scores(q)) { StringBuilder sb = new StringBuilder(); for (double v : row) sb.append(String.format(Locale.ROOT, "%.10f ", v)); System.out.println(sb.toString().trim()); }
    }
}
