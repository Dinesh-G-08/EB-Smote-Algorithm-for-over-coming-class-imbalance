import java.io.BufferedReader;
import java.io.InputStreamReader;
import java.util.ArrayList;
import java.util.List;
import java.util.Locale;

/**
 * Test harness for Metrics.java.  Reads cases from standard input, one per line:
 *     threshold ; y1 y2 y3 ... ; s1 s2 s3 ...
 * and prints for every case:  typeI typeII precision auroc auprc tp fn fp tn
 * verify_metrics.py compares these numbers with scikit-learn.
 */
public class MetricsCheck {
    public static void main(String[] args) throws Exception {
        BufferedReader br = new BufferedReader(new InputStreamReader(System.in));
        String line;
        while ((line = br.readLine()) != null) {
            if (line.isBlank()) continue;
            String[] part = line.split(";");
            double thr = Double.parseDouble(part[0].trim());
            String[] ys = part[1].trim().split("\\s+"), ss = part[2].trim().split("\\s+");
            int[] y = new int[ys.length];
            double[] s = new double[ss.length];
            for (int i = 0; i < y.length; i++) { y[i] = Integer.parseInt(ys[i]); s[i] = Double.parseDouble(ss[i]); }
            Metrics.Result r = Metrics.evaluate(s, y, thr);
            System.out.println(String.format(Locale.ROOT, "%.12f %.12f %.12f %.12f %.12f %d %d %d %d",
                    r.typeI, r.typeII, r.precision, r.auroc, r.auprc, r.tp, r.fn, r.fp, r.tn));
        }
    }
}
