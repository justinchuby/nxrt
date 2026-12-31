# JNI looks up exact names, field types and constructor descriptors.
-keep class ai.nxrt.Native { native <methods>; }
-keep class ai.nxrt.Tensor {
    int dtype;
    long[] shape;
    byte[] data;
    <init>(int, long[], byte[]);
}
-keep class ai.nxrt.NxrtException { <init>(int, byte[]); }
-keep class ai.nxrt.HubNative { native <methods>; }
-keep class ai.nxrt.ModelPort { <init>(byte[], int, long[], int); }
-keep class ai.nxrt.SessionDiagnostics {
    <init>(byte[], boolean, boolean, long, long, long, long, long, long, long, long);
}
-keep class ai.nxrt.ModelDeclaration {
    <init>(long, long, long, ai.nxrt.ModelPort[], ai.nxrt.ModelPort[]);
}
-keep class ai.nxrt.ExecutionRegion { <init>(byte[], byte[], long, long); }
-keep class ai.nxrt.SessionPlacement {
    <init>(byte[], long, boolean, long, long, byte[]);
}
-keep class ai.nxrt.StateNative { native <methods>; }
-keep class ai.nxrt.TextNative { native <methods>; }
-keep class ai.nxrt.ConcurrencyLimiterNative { native <methods>; }
-keep class ai.nxrt.GenerationNative { native <methods>; }
-keep class ai.nxrt.Turn { boolean receive(int, byte[]); }
-keep class ai.nxrt.WorkflowNative { native <methods>; }
-keep class ai.nxrt.ModelNative { native <methods>; }
-keep class ai.nxrt.StreamNative { native <methods>; }
-keep class ai.nxrt.UtteranceNative { native <methods>; }
