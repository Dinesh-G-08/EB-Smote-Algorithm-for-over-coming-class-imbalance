import java.io.BufferedReader;
import java.io.InputStreamReader;
import java.util.Locale;

/**
 * Test harness for McMetrics.java. Input line:  K ; y1 y2 ... ; s11 s12 ... s1K s21 ...   (scores row by row)
 * Output line: the 8 macro metrics (fractions) followed by the K per-class recalls.
 */
public class McMetricsCheck {
    public static void main(String[] a) throws Exception {
        BufferedReader br = new BufferedReader(new InputStreamReader(System.in));
        String line;
        while ((line = br.readLine()) != null) {
            if (line.isBlank()) continue;
            String[] p = line.split(";");
            int k = Integer.parseInt(p[0].trim());
            String[] ys = p[1].trim().split("\\s+"), ss = p[2].trim().split("\\s+");
            int n = ys.length;
            int[] y = new int[n];
            double[][] s = new double[n][k];
            for (int i = 0; i < n; i++) {
                y[i] = Integer.parseInt(ys[i]);
                for (int c = 0; c < k; c++) s[i][c] = Double.parseDouble(ss[i * k + c]);
            }
            McMetrics.Result r = McMetrics.evaluate(s, y, k);
            StringBuilder sb = new StringBuilder();
            for (double v : r.m) sb.append(String.format(Locale.ROOT, "%.12f ", v));
            for (double v : r.recall) sb.append(String.format(Locale.ROOT, "%.12f ", v));
            System.out.println(sb.toString().trim());
        }
    }
}
