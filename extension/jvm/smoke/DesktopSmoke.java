/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

import com.facebook.soloader.nativeloader.NativeLoader;
import com.facebook.soloader.nativeloader.NativeLoaderDelegate;
import org.pytorch.executorch.EValue;
import org.pytorch.executorch.Module;
import org.pytorch.executorch.Tensor;
import org.pytorch.executorch.jvm.DesktopNativeLoader;

/**
 * End-to-end smoke test for the desktop JVM flow: loads libexecutorch from the packaged
 * natives/ directory through DesktopNativeLoader, runs ModuleAdd.pte, and checks the output.
 *
 * <p>Usage: java -cp &lt;classes:natives:jars&gt; DesktopSmoke /path/to/ModuleAdd.pte
 *
 * <p>Mirrors testAdd in extension/android's ModuleE2ETest.
 */
public final class DesktopSmoke {

  public static void main(String[] args) {
    if (args.length != 1) {
      System.err.println("usage: DesktopSmoke <path-to-ModuleAdd.pte>");
      System.exit(2);
    }

    // Rule 3 (extension/java/README.md): on desktop the app wires native loading
    // before touching any ExecuTorch class.
    NativeLoader.init(
        new NativeLoaderDelegate() {
          @Override
          public boolean loadLibrary(String shortName, int flags) {
            DesktopNativeLoader.loadLibrary(shortName);
            return true;
          }

          @Override
          public String getLibraryPath(String libName) {
            return libName; // unused: loadLibrary loads by absolute path
          }

          @Override
          public int getSoSourcesVersion() {
            return 0;
          }
        });

    Module module = Module.load(args[0]);
    try {
      Tensor x = Tensor.fromBlob(new float[] {1f, 2f, 3f, 4f}, new long[] {2, 2});
      Tensor y = Tensor.fromBlob(new float[] {5f, 6f, 7f, 8f}, new long[] {2, 2});
      // ModuleAdd computes torch.add(x, y, alpha=alpha); see ModuleE2ETest.testAdd.
      EValue[] results = module.forward(EValue.from(x), EValue.from(y), EValue.from(1.0));

      if (!results[0].isTensor()) {
        throw new AssertionError("expected tensor output");
      }
      float[] actual = results[0].toTensor().getDataAsFloatArray();
      float[] expected = {6f, 8f, 10f, 12f};
      for (int i = 0; i < expected.length; i++) {
        if (Math.abs(actual[i] - expected[i]) > 1e-5f) {
          throw new AssertionError(
              "mismatch at " + i + ": expected " + expected[i] + ", got " + actual[i]);
        }
      }
      System.out.println("SMOKE OK: forward([1..4],[5..8]) -> "
          + java.util.Arrays.toString(actual));
    } finally {
      module.destroy();
    }
  }
}
