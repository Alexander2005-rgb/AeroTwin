DENSITY = 8190.0
SPECIFIC_HEAT = 435.0

LENGTH = 0.02
TIME_MAX = 10.0

T_REF = 300.0
T_SCALE = 500.0


def conductivity_to_alpha(k):

    return k / (DENSITY * SPECIFIC_HEAT)


def alpha_to_conductivity(alpha):

    return alpha * DENSITY * SPECIFIC_HEAT


def normalise_alpha(alpha):

    return alpha * TIME_MAX / LENGTH**2


def physical_alpha(alpha_star):

    return alpha_star * LENGTH**2 / TIME_MAX


def denormalise_temperature(T):

    return T_REF + T_SCALE * T