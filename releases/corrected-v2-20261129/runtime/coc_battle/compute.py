"""CPU battle defaults and GPU model compute; report the backend actually executing."""

def resolve_model_device(requested='auto'):
    import torch
    requested='auto' if requested is None else str(requested)
    if requested=='cpu':return torch.device('cpu')
    device=torch.device('cuda:0' if requested=='auto' else requested)
    if device.type!='cuda':raise ValueError('Supported model devices: auto, cpu, cuda[:index]')
    if not torch.cuda.is_available():return torch.device('cpu')
    index=0 if device.index is None else device.index
    if index>=torch.cuda.device_count():raise ValueError(f'CUDA device index out of range: {index}')
    device=torch.device('cuda',index)
    try:
        # Check initialization/allocation before choosing a device. Errors during
        # model execution are not swallowed or retried with different hardware.
        torch.empty(1,device=device)
    except RuntimeError:
        return torch.device('cpu')
    return device

def select_battle_backend(requested='auto',*,has_host_service=False,gpu_device=None):
    """Report the selected full engine using the caller's resolved CUDA device.

    Device initialization belongs to the owning environment, so a status query
    cannot claim GPU execution merely because this machine has a GPU.
    """
    if requested not in ('auto','gpu','android','host-bionic'):raise ValueError('Unknown battle backend')
    if requested=='gpu':
        raise ValueError('GPU battle simulation is retired; use auto, host-bionic or android. GPU model training remains supported.')
    actual=('host-bionic' if has_host_service else 'android') if requested=='auto' else requested
    return dict(requested=requested,preferred=('host-bionic' if has_host_service else 'android') if requested=='auto' else requested,
                actual=actual,fallback_reason=None)
