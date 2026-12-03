"""Resolve full-tank unit conversion differences under reflection about the vertical centreplane."""
import math


def split_energy(field, sign):
    """Mean-squared parts preserving and breaking the reflection law for a MAC field."""
    image = sign*field.flip((1,))
    symmetric = ((field+image)*.5).square().mean().item()
    asymmetric = ((field-image)*.5).square().mean().item()
    total = field.square().mean().item()
    if not math.isclose(symmetric+asymmetric,total,rel_tol=2e-13,abs_tol=1e-300):
        raise ValueError("reflection components do not recover the field's mean square")
    return symmetric, asymmetric


class ReflectionAudit:
    def __init__(self, duration):
        if duration <= 0.:
            raise ValueError("a reflection audit requires a positive duration")
        self.times = [duration*f for f in (.125,.25,.5,1.)]
        self.elapsed = 0.
        self.previous = {}
        self.integrals = {}
        self.samples = []

    def observe(self, si, scaled, speed, pressure_scale):
        error = si.p - pressure_scale*scaled.p
        fields = (("alpha",si.alpha-scaled.alpha,1), ("u_m_s",si.u-speed*scaled.u,-1),
                  ("v_m_s",si.v-speed*scaled.v,1), ("mean_free_p_Pa",error-error.mean(),1))
        energies = {}
        for name,field,sign in fields:
            current = split_energy(field,sign)
            previous = self.previous.get(name,(0.,0.))
            integrated = self.integrals.setdefault(name,[0.,0.])
            for i in (0,1):
                integrated[i] += .5*(current[i]+previous[i])*(si.time-self.elapsed)
            self.previous[name] = current
            energies[name] = current
        self.elapsed = si.time
        while len(self.samples)<len(self.times) and si.time >= self.times[len(self.samples)]:
            self.samples.append(dict(requested_s=self.times[len(self.samples)],accepted_s=si.time,
                                     fields={k:self.components(v,1.) for k,v in energies.items()}))

    @staticmethod
    def components(energies, duration):
        a,b=energies
        return dict(preserving_rms=math.sqrt(a/duration),breaking_rms=math.sqrt(b/duration),
                    breaking_energy_fraction=b/(a+b) if a+b else None)

    def result(self):
        return dict(end_s=self.elapsed,samples=self.samples,
                    time_rms={k:self.components(v,self.elapsed) for k,v in self.integrals.items()} if self.elapsed else {})
