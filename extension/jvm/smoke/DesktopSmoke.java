/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

import java.util.concurrent.CyclicBarrier;
import java.util.concurrent.atomic.AtomicReference;
import org.pytorch.executorch.EValue;
import org.pytorch.executorch.ExecuTorchRuntime;
import org.pytorch.executorch.Module;
import org.pytorch.executorch.Tensor;

/**
 * End-to-end smoke test for the desktop JVM flow: calls Module.load with no loader setup, runs
 * ModuleAdd.pte using only the built jars, and checks the output.
 *
 * <p>Usage: java -cp &lt;executorch-jar:natives-jar:runtime-jars&gt; DesktopSmoke
 * /path/to/ModuleAdd.pte. Use the single argument --read-log to test readLogBufferStatic as the
 * first ExecuTorch call in a fresh JVM.
 *
 * <p>Mirrors testAdd in extension/android's ModuleE2ETest.
 */
public final class DesktopSmoke {

  public static void main(String[] args) {
    try {
      run(args);
    } catch (Throwable t) {
      t.printStackTrace();
      System.exit(1);
    }
  }

  private static void run(String[] args) throws Exception {
    if (args.length == 1 && args[0].equals("--read-log")) {
      String[] entries = Module.readLogBufferStatic();
      if (entries == null) {
        throw new AssertionError("readLogBufferStatic returned null");
      }
      System.out.println("SMOKE OK: direct readLogBufferStatic first use; entries=" + entries.length);
      return;
    }
    if (args.length != 1) {
      System.err.println("usage: DesktopSmoke <path-to-ModuleAdd.pte> | --read-log");
      System.exit(2);
    }

    verifyConcurrentFirstUse(args[0]);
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

  private static void verifyConcurrentFirstUse(String modelPath) throws Exception {
    CyclicBarrier barrier = new CyclicBarrier(2);
    AtomicReference<Throwable> failure = new AtomicReference<>();
    Thread moduleThread =
        new Thread(
            () -> {
              try {
                barrier.await();
                Module module = Module.load(modelPath);
                module.destroy();
              } catch (Throwable t) {
                failure.compareAndSet(null, t);
              }
            },
            "executorch-module-first-use");
    Thread runtimeThread =
        new Thread(
            () -> {
              try {
                barrier.await();
                ExecuTorchRuntime.getRegisteredBackends();
              } catch (Throwable t) {
                failure.compareAndSet(null, t);
              }
            },
            "executorch-runtime-first-use");

    moduleThread.start();
    runtimeThread.start();
    moduleThread.join(30_000);
    runtimeThread.join(30_000);
    if (moduleThread.isAlive() || runtimeThread.isAlive()) {
      Thread.getAllStackTraces()
          .forEach(
              (thread, frames) -> {
                if (thread.getName().startsWith("executorch-")) {
                  System.err.println(thread.getName() + " is " + thread.getState());
                  for (StackTraceElement frame : frames) {
                    System.err.println("  at " + frame);
                  }
                }
              });
      throw new AssertionError("concurrent Module/ExecuTorchRuntime first use deadlocked");
    }
    if (failure.get() != null) {
      throw new AssertionError("concurrent first use failed", failure.get());
    }
    System.out.println("SMOKE OK: concurrent Module/ExecuTorchRuntime first use");
  }
}
