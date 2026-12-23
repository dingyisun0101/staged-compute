use cubecl::client::Client;
use cubecl_environment::stream::Stream;
use cubecl_runtime::runtime::Runtime;
use std::sync::OnceLock;

/// CubeCL client and stable logical stream for one execution context.
pub(crate) struct Cpu {
    /// Type-erased CubeCL runtime client, never a separate native worker pool.
    client: OnceLock<Client>,
    /// Validated device identity, without starting its runtime for host-only work.
    device: cubecl_cpu::CpuDevice,
    /// Identity remains stable when Workflow moves calls across OS threads.
    pub(crate) stream: Stream,
}

impl Cpu {
    /// Retains the CPU device without starting its shared runtime.
    pub(crate) fn new() -> crate::Result<Self> {
        let device = cubecl_cpu::CpuDevice;
        Ok(Self {
            client: OnceLock::new(),
            device,
            stream: Stream::new(),
        })
    }

    /// Initializes CubeCL only when a primitive requests backend services.
    pub(crate) fn client(&self) -> &Client {
        self.client
            .get_or_init(|| cubecl_cpu::CpuRuntime::client(&self.device))
    }

    #[cfg(test)]
    pub(crate) fn is_initialized(&self) -> bool {
        self.client.get().is_some()
    }
}
