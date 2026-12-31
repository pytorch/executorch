# ExecuTorch Audio

Use [`export_audio`](export/README.md) to turn a checkpoint into a model
directory. Pass that directory to [`et_audio`](apps/cli/et_audio.cpp) or load
it in a C++ application with the [audio runtime](runtime/README.md).

The [frontend](frontend/) contains shared audio preprocessing code.
See the [export guide](export/CONTRIBUTING.md) and
[runtime guide](runtime/CONTRIBUTING.md) to add a model.

The [audio skills](.agents/skills/) use the
[Agent Plugins specification](https://agent-plugins.org/specification).
