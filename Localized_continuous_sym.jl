#Computer assisted proof of a solution for the 2D Swift Hohenberg equation 
# The following code computes the solution and rigorously proves the results given in section 6 of
# "Proving the existence of localized solutions with continuous symmetries in the planar Swift–Hohenberg PDE"  D. Blanco 

#####################################################################################################################################################################

# Needed packages
using RadiiPolynomial, LinearAlgebra, JLD2

#####################################################################################################################################################################


#################################### List of the needed functions : go directly to line 606 for the main code ################################################# 

# Computes the result in Lemma 4.2 of "The 2D Gray-Scott system of equations: constructive proofs of existence of localized stationary patterns" M. Cadiot and D. Blanco
function φ(A,B,C,D)
    O₁ = max(A,D) + max(B,C)
    O₂ = sqrt(A^2 + D^2 + B^2 + C^2)
    return min(O₁,O₂)
end

function _gₖ_coeffs_mid(Ū,N₀,K)
    ∂_θŪ = Sequence(Fourier(K,frequency(Ū)[1])⊗Fourier(K,frequency(Ū)[1]), complex.((zeros((2K+1)^2))))
    for k₁ = -K:K 
        for k₂ = -K:K 
            for n₁ = -N₀:(k₁-1)
                ∂_θŪ[(k₁,k₂)] += k₂*((-1)^(n₁-k₁)*Ū[(n₁,k₂)])/(n₁-k₁)
            end
            for n₁ = (k₁+1):N₀
                ∂_θŪ[(k₁,k₂)] += k₂*((-1)^(n₁-k₁)*Ū[(n₁,k₂)])/(n₁-k₁)
            end
            for n₂ = -N₀:(k₂-1)
                ∂_θŪ[(k₁,k₂)] -= (k₁)*((-1)^(n₂-k₂)*Ū[(k₁,n₂)])/(n₂-k₂)
            end
            for n₂ = (k₂+1):N₀
                ∂_θŪ[(k₁,k₂)] -= (k₁)*((-1)^(n₂-k₂)*Ū[(k₁,n₂)])/(n₂-k₂)
            end
        end
    end
    return ∂_θŪ
end

# Performs the action of the operator J from Appendix C.
function J(U)
    N = order(U)[1]
    f = frequency(U)[1]
    fourier_ee = CosFourier(N,f) ⊗ CosFourier(N,f)
    fourier_eo = CosFourier(N,f) ⊗ SinFourier(N,f)
    fourier_oe = SinFourier(N,f) ⊗ CosFourier(N,f)
    fourier_oo = SinFourier(N,f) ⊗ SinFourier(N,f)
    fourier_b = fourier_ee × fourier_eo × fourier_oe × fourier_oo
    𝐔 = Sequence(fourier_b, interval.(zeros((2N+1)^2)))
    for n₁ = 0:N 
        for n₂ = 0:N 
            if (n₁ == 0) & (n₂ == 0)
                component(𝐔,1)[(0,0)] = real(U[(0,0)])
            elseif (n₁ >= 1) & (n₂ == 0)
                component(𝐔,1)[(n₁,0)] = real(interval(1/2) * (U[(n₁,0)] + U[(-n₁,0)]))
                component(𝐔,3)[(n₁,0)] = real(interval(1im/2) * (U[(n₁,0)] - U[(-n₁,0)]))
            elseif (n₁ == 0) & (n₂ >= 1)
                component(𝐔,1)[(0,n₂)] = real(interval(1/2) * (U[(0,n₂)] + U[(0,-n₂)]))
                component(𝐔,2)[(0,n₂)] = real(interval(1im/2) * (U[(0,n₂)] - U[(0,-n₂)]))
            else
                component(𝐔,1)[(n₁,n₂)] = real(interval(1/4) * (U[(n₁,n₂)] + U[(-n₁,n₂)] + U[(n₁,-n₂)] + U[(-n₁,-n₂)]))
                component(𝐔,2)[(n₁,n₂)] = real(interval(1im/4) * (U[(n₁,n₂)] + U[(-n₁,n₂)] - U[(n₁,-n₂)] - U[(-n₁,-n₂)]))
                component(𝐔,3)[(n₁,n₂)] = real(interval(1im/4) * (U[(n₁,n₂)] - U[(-n₁,n₂)] + U[(n₁,-n₂)] - U[(-n₁,-n₂)]))
                component(𝐔,4)[(n₁,n₂)] = real(interval(-1/4)* (U[(n₁,n₂)] - U[(-n₁,n₂)] - U[(n₁,-n₂)] + U[(-n₁,-n₂)]))
            end
        end
    end
    return 𝐔
end

# The inverse, J⁻¹ from Appendix C.
function J⁻¹(𝐔)
    N = order(𝐔)[1][1]
    f = frequency(𝐔)[1][1]
    fourier = Fourier(N,f) ⊗ Fourier(N,f)
    U = Sequence(fourier, interval.(complex.(zeros((2N+1)^2))))
    for n₁ = -N:N 
        for n₂ = -N:N 
            if (n₁ == 0) & (n₂ == 0)
                U[(0,0)] = component(𝐔,1)[(0,0)]
            elseif (n₁ != 0) & (n₂ == 0)
                U[(n₁,0)] = component(𝐔,1)[(abs(n₁),0)] - interval(1im)*interval(sign(n₁))*component(𝐔,3)[(abs(n₁),0)]
            elseif (n₁ == 0) & (n₂ != 0)
                U[(0,n₂)] = component(𝐔,1)[(0,abs(n₂))] - interval(1im)*interval(sign(n₂))*component(𝐔,2)[(0,abs(n₂))]
            else
                U[(n₁,n₂)] = component(𝐔,1)[(abs(n₁),abs(n₂))] - interval(1im)*interval(sign(n₂))*component(𝐔,2)[(abs(n₁),abs(n₂))] - interval(1im)*interval(sign(n₁))*component(𝐔,3)[(abs(n₁),abs(n₂))] - interval(sign(n₁))*interval(sign(n₂))*component(𝐔,4)[(abs(n₁),abs(n₂))]
            end
        end
    end
    return U
end

function J_big(U)
    N = order(U)[1]
    f = frequency(U)[1]
    fourier_ee = CosFourier(N,f) ⊗ CosFourier(N,f)
    fourier_eo = CosFourier(N,f) ⊗ SinFourier(N,f)
    fourier_oe = SinFourier(N,f) ⊗ CosFourier(N,f)
    fourier_oo = SinFourier(N,f) ⊗ SinFourier(N,f)
    fourier_b = fourier_ee × fourier_eo × fourier_oe × fourier_oo
    𝐔 = Sequence(fourier_b, interval.(big.(zeros((2N+1)^2))))
    for n₁ = 0:N 
        for n₂ = 0:N 
            if (n₁ == 0) & (n₂ == 0)
                component(𝐔,1)[(0,0)] = real(U[(0,0)])
            elseif (n₁ >= 1) & (n₂ == 0)
                component(𝐔,1)[(n₁,0)] = real(interval(big(1/2)) * (U[(n₁,0)] + U[(-n₁,0)]))
                component(𝐔,3)[(n₁,0)] = real(interval(big(1im/2)) * (U[(n₁,0)] - U[(-n₁,0)]))
            elseif (n₁ == 0) & (n₂ >= 1)
                component(𝐔,1)[(0,n₂)] = real(interval(big(1/2)) * (U[(0,n₂)] + U[(0,-n₂)]))
                component(𝐔,2)[(0,n₂)] = real(interval(big(1im/2)) * (U[(0,n₂)] - U[(0,-n₂)]))
            else
                component(𝐔,1)[(n₁,n₂)] = real(interval(big(1/4)) * (U[(n₁,n₂)] + U[(-n₁,n₂)] + U[(n₁,-n₂)] + U[(-n₁,-n₂)]))
                component(𝐔,2)[(n₁,n₂)] = real(interval(big(1im/4)) * (U[(n₁,n₂)] + U[(-n₁,n₂)] - U[(n₁,-n₂)] - U[(-n₁,-n₂)]))
                component(𝐔,3)[(n₁,n₂)] = real(interval(big(1im/4)) * (U[(n₁,n₂)] - U[(-n₁,n₂)] + U[(n₁,-n₂)] - U[(-n₁,-n₂)]))
                component(𝐔,4)[(n₁,n₂)] = real(interval(big(-1/4))* (U[(n₁,n₂)] - U[(-n₁,n₂)] - U[(n₁,-n₂)] + U[(-n₁,-n₂)]))
            end
        end
    end
    return 𝐔
end

function J⁻¹_big(𝐔)
    N = order(𝐔)[1][1]
    f = frequency(𝐔)[1][1]
    fourier = Fourier(N,f) ⊗ Fourier(N,f)
    U = Sequence(fourier, interval.(complex.(big.(zeros((2N+1)^2)))))
    for n₁ = -N:N 
        for n₂ = -N:N 
            if (n₁ == 0) & (n₂ == 0)
                U[(0,0)] = component(𝐔,1)[(0,0)]
            elseif (n₁ != 0) & (n₂ == 0)
                U[(n₁,0)] = component(𝐔,1)[(abs(n₁),0)] - interval(big(1im))*interval(big(sign(n₁)))*component(𝐔,3)[(abs(n₁),0)]
            elseif (n₁ == 0) & (n₂ != 0)
                U[(0,n₂)] = component(𝐔,1)[(0,abs(n₂))] - interval(big(1im))*interval(big(sign(n₂)))*component(𝐔,2)[(0,abs(n₂))]
            else
                U[(n₁,n₂)] = component(𝐔,1)[(abs(n₁),abs(n₂))] - interval(big(1im))*interval(big(sign(n₂)))*component(𝐔,2)[(abs(n₁),abs(n₂))] - interval(big(1im))*interval(big(sign(n₁)))*component(𝐔,3)[(abs(n₁),abs(n₂))] - interval(big(sign(n₁)))*interval(big(sign(n₂)))*component(𝐔,4)[(abs(n₁),abs(n₂))]
            end
        end
    end
    return U
end

function J⁻¹_mid(𝐔)
    N = order(𝐔)[1][1]
    f = frequency(𝐔)[1][1]
    fourier = Fourier(N,f) ⊗ Fourier(N,f)
    U = Sequence(fourier, complex.(zeros((2N+1)^2)))
    for n₁ = -N:N 
        for n₂ = -N:N 
            if (n₁ == 0) & (n₂ == 0)
                U[(0,0)] = component(𝐔,1)[(0,0)]
            elseif (n₁ != 0) & (n₂ == 0)
                U[(n₁,0)] = component(𝐔,1)[(abs(n₁),0)] - 1im*sign(n₁)*component(𝐔,3)[(abs(n₁),0)]
            elseif (n₁ == 0) & (n₂ != 0)
                U[(0,n₂)] = component(𝐔,1)[(0,abs(n₂))] - 1im*sign(n₂)*component(𝐔,2)[(0,abs(n₂))]
            else
                U[(n₁,n₂)] = component(𝐔,1)[(abs(n₁),abs(n₂))] - 1im*sign(n₂)*component(𝐔,2)[(abs(n₁),abs(n₂))] - 1im*sign(n₁)*component(𝐔,3)[(abs(n₁),abs(n₂))] - sign(n₁)*sign(n₂)*component(𝐔,4)[(abs(n₁),abs(n₂))]
            end
        end
    end
    return U
end

# Computes the operator L as a vector. Note that its action can be represented as a vector since it is diagonal.
function build_L_vector(N::Int, ω, μ)
    ω² = ω^2
    
    # Helper to evaluate λ_{k1, k2} on any index ranges r1 × r2
    # Note: In RadiiPolynomial.jl, TensorSpace(S1, S2) iterates k1 (inner) then k2 (outer)
    sector_diag(r1, r2) = [(exact(1) - ω² * (interval(k1)^2 + interval(k2)^2))^2 + μ for k2 in r2 for k1 in r1]

    L_ee = sector_diag(0:N, 0:N)
    L_eo = sector_diag(0:N, 1:N)
    L_oe = sector_diag(1:N, 0:N)
    L_oo = sector_diag(1:N, 1:N)

    return L_ee, L_eo, L_oe, L_oo
end

function build_L_vector_big(N::Int, ω, μ)
    ω² = ω^2
    
    # Helper to evaluate λ_{k1, k2} on any index ranges r1 × r2
    # Note: In RadiiPolynomial.jl, TensorSpace(S1, S2) iterates k1 (inner) then k2 (outer)
    sector_diag(r1, r2) = [(exact(1) - ω² * (interval(k1)^2 + interval(k2)^2))^2 + μ for k2 in r2 for k1 in r1]

    L_ee = sector_diag(0:N, 0:N)
    L_eo = sector_diag(0:N, 1:N)
    L_oe = sector_diag(1:N, 0:N)
    L_oo = sector_diag(1:N, 1:N)

    return L_ee, L_eo, L_oe, L_oo
end

# This is the full L as a vector on full Fourier sequences.
function build_L_vector_full(N::Int, ω, μ)
    ω² = ω^2
    
    # Helper to evaluate λ_{k1, k2} on any index ranges r1 × r2
    # Note: In RadiiPolynomial.jl, TensorSpace(S1, S2) iterates k1 (inner) then k2 (outer)
    sector_diag(r1, r2) = [(exact(1) - ω² * (interval(k1)^2 + interval(k2)^2))^2 + μ for k2 in r2 for k1 in r1]

    L = sector_diag(-N:N, -N:N)

    return L
end

function build_L_vector_full_big(N::Int, ω, μ)
    ω² = ω^2
    
    # Helper to evaluate λ_{k1, k2} on any index ranges r1 × r2
    # Note: In RadiiPolynomial.jl, TensorSpace(S1, S2) iterates k1 (inner) then k2 (outer)
    sector_diag(r1, r2) = [(exact(1) - ω² * (interval(big(k1))^2 + interval(big(k2))^2))^2 + μ for k2 in r2 for k1 in r1]

    L = sector_diag(-N:N, -N:N)

    return L
end

# Computes the trace 
# Note that we have four traces as J(Ū) produces four components with different symmetries.
function _trace1(N)
    s = CosFourier(N,1.0)⊗CosFourier(N,1.0)
    M = dimension(s)
    T¹⁰ = zeros(N+1,M) ; T¹² = zeros(N+1,M)
    T²⁰ = zeros(N+1,M) ; T²² = zeros(N+1,M)
    for n₁ = 0:N
        for n₂ = 0:N
            j  = RadiiPolynomial._findposition((n₁,n₂),s)
            α₁ = n₁ == 0 ? 1 : 2
            α₂ = n₂ == 0 ? 1 : 2
            T¹⁰[n₂+1,j] = α₁*(-1)^n₁
            T¹²[n₂+1,j] = α₁*n₁^2*(-1)^n₁
            T²⁰[n₁+1,j] = α₂*(-1)^n₂
            T²²[n₁+1,j] = α₂*n₂^2*(-1)^n₂
        end
    end
    return [T¹⁰ ; T¹² ; T²⁰[3:end,:] ; T²²[3:end,:]]
end

function _trace2(N)
    s = CosFourier(N,1.0)⊗SinFourier(N,1.0)
    M = dimension(s)
    T¹⁰ = zeros(N,M)   ; T¹² = zeros(N,M)      # boundary x₁ = d, rows n₂ = 1:N
    T²¹ = zeros(N+1,M) ; T²³ = zeros(N+1,M)    # boundary x₂ = d, rows n₁ = 0:N
    for n₁ = 0:N
        for n₂ = 1:N
            j  = RadiiPolynomial._findposition((n₁,n₂),s)
            α₁ = n₁ == 0 ? 1 : 2
            T¹⁰[n₂,j]   = α₁*(-1)^n₁
            T¹²[n₂,j]   = α₁*n₁^2*(-1)^n₁
            T²¹[n₁+1,j] = n₂*(-1)^n₂
            T²³[n₁+1,j] = n₂^3*(-1)^n₂
        end
    end
    return [T¹⁰ ; T¹² ; T²¹[3:end,:] ; T²³[3:end,:]]
end

function _trace3(N)
    s = SinFourier(N,1.0)⊗CosFourier(N,1.0)
    M = dimension(s)
    T¹¹ = zeros(N+1,M) ; T¹³ = zeros(N+1,M)    # boundary x₁ = d, rows n₂ = 0:N
    T²⁰ = zeros(N,M)   ; T²² = zeros(N,M)      # boundary x₂ = d, rows n₁ = 1:N
    for n₁ = 1:N
        for n₂ = 0:N
            j  = RadiiPolynomial._findposition((n₁,n₂),s)
            α₂ = n₂ == 0 ? 1 : 2
            T¹¹[n₂+1,j] = n₁*(-1)^n₁
            T¹³[n₂+1,j] = n₁^3*(-1)^n₁
            T²⁰[n₁,j]   = α₂*(-1)^n₂
            T²²[n₁,j]   = α₂*n₂^2*(-1)^n₂
        end
    end
    return [T¹¹ ; T¹³ ; T²⁰[3:end,:] ; T²²[3:end,:]]
end

function _trace4(N)
    s = SinFourier(N,1.0)⊗SinFourier(N,1.0)
    M = dimension(s)
    T¹¹ = zeros(N,M) ; T¹³ = zeros(N,M)    # boundary x₁ = d, rows n₂ = 1:N
    T²¹ = zeros(N,M) ; T²³ = zeros(N,M)    # boundary x₂ = d, rows n₁ = 1:N
    for n₁ = 1:N
        for n₂ = 1:N
            j = RadiiPolynomial._findposition((n₁,n₂),s)
            T¹¹[n₂,j] = n₁*(-1)^n₁
            T¹³[n₂,j] = n₁^3*(-1)^n₁
            T²¹[n₁,j] = n₂*(-1)^n₂
            T²³[n₁,j] = n₂^3*(-1)^n₂
        end
    end
    return [T¹¹ ; T¹³ ; T²¹[3:end,:] ; T²³[3:end,:]]
end

# This is the trace of order s for the Ξⱼ's.
# Note that we only need three here as the odd × odd component already is 0 on the boundary.
function _trace01(N)
    s = CosFourier(N,1.0)⊗CosFourier(N,1.0)
    M = dimension(s)
    T¹⁰ = zeros(N+1,M) ; T²⁰ = zeros(N+1,M)
    for n₁ = 0:N
        for n₂ = 0:N
            j  = RadiiPolynomial._findposition((n₁,n₂),s)
            α₁ = n₁ == 0 ? 1 : 2
            α₂ = n₂ == 0 ? 1 : 2
            T¹⁰[n₂+1,j] = α₁*(-1)^n₁
            T²⁰[n₁+1,j] = α₂*(-1)^n₂
        end
    end
    return [T¹⁰ ; T²⁰[2:end,:]]
end

function _trace02(N)
    s = CosFourier(N,1.0)⊗SinFourier(N,1.0)
    M = dimension(s)
    T¹⁰ = zeros(N,M)
    for n₁ = 0:N
        for n₂ = 1:N
            α₁ = n₁ == 0 ? 1 : 2
            T¹⁰[n₂, RadiiPolynomial._findposition((n₁,n₂),s)] = α₁*(-1)^n₁
        end
    end
    return T¹⁰
end

function _trace03(N)
    s = SinFourier(N,1.0)⊗CosFourier(N,1.0)
    M = dimension(s)
    T²⁰ = zeros(N,M)
    for n₁ = 1:N
        for n₂ = 0:N
            α₂ = n₂ == 0 ? 1 : 2
            T²⁰[n₁, RadiiPolynomial._findposition((n₁,n₂),s)] = α₂*(-1)^n₂
        end
    end
    return T²⁰
end


# M is the part of the formula being inverted in BigFloat.
# b is SᵀU₀ before tracing in BigFloat.
# The output x is multiplied by L⁻¹Sᵀx for solution.
function solve_linear_big(M,b,precis)
    setprecision(precis)

    x = interval.(big.(mid.(M)\mid.(b)))
    Minv = interval.((inv((mid.(M)))))
    N = size(b)[1]
    Id = interval.(big.(1.0*I[1:N,1:N]))

    Z1 = opnorm(LinearOperator(Id - M*Minv),Inf)

    
    if inf(interval(1)-Z1) >0
        Y0 = norm(Minv*(M*x-b),Inf)
        rmin = big.(sup(Y0/inf(1-Z1)))

        return interval.(inf.(real(x)) .+1im*inf.(imag(x)).-rmin,sup.(real(x)).+1im*sup.(imag(x)).+rmin)
    else
        return NaN
    end
end

function solve_linear(M,b)

    x = interval.((mid.(M)\mid.(b)))
    Minv = interval.((inv((mid.(M)))))
    N = size(b)[1]
    Id = interval.((1.0*I[1:N,1:N]))

    Z1 = opnorm(LinearOperator(Id - M*Minv),Inf)
    
    if inf(interval(1)-Z1) >0
        Y0 = norm(Minv*(M*x-b),Inf)
        rmin = (sup(Y0/inf(1-Z1)))

        return interval.(inf.(real(x)) .+1im*inf.(imag(x)).-rmin,sup.(real(x)).+1im*sup.(imag(x)).+rmin)
    else
        return NaN
    end
end

# Functions which help us compute C₀f.
function bessel_conj(r,θ,μ,b)

    z = abs(r*b)

    γ = interval(0.57721566490153286060,0.57721566490153286061)
    Hn = interval(0.)

    f = interval(0.)
    N = 10

    for m=0:N
        
        c = z^(exact(2*m))/(interval(4.0)^exact(m)*interval(factorial(m))^exact(2))*( (Hn - γ -log(z/exact(2)))*sin(exact(2*m)*θ) - θ*cos(exact(2*m)*θ) )
        f = f+c 
        Hn = Hn + exact(1)/(interval(m)+exact(1))
    end
    
     z = (exact(4) + interval(sup(abs(log(z/exact(2))))) + abs(θ))/(exact(3)*interval(4)^exact(N)*interval(factorial(N+1)))
     f = exact(1)/sqrt(μ)*(f+z)
    
    return f
    
end

function test_bessel_inequality(a,b,μ)

    # Definition of the constants introduced in Section 3.5.1 and Proposition 3.1
    θ = -atan(sqrt(μ)/(exact(4)*a^2))
    β = π/(exact(2)*sqrt(interval(2))*a*θ^2)
    δ = exact(0.0001)
    ϵ = minimum([exact(1)/abs(b) sqrt(μ)*δ/((exp(interval(1/4))-exact(1))*abs(b)*(exact(4)+exp(-interval(1))-θ))])

    #initialization of C0, in particular, by construction this constant deals with the case [0,ϵ] in the  verification of C0
    C0 = exp(sqrt(interval(2))*a*ϵ)*(δ - θ/sqrt(μ)) 
    
    # Choice of the length of the intervals (In) used in the computer assisted verification (as described in Section 3.5.1)
    di = 0.001
    
    for i=inf(ϵ):di:sup(β)
        In = interval(i,i+di)
        f = bessel_conj(In,θ,μ,b) #construction of the rigorous enclosure of f_0(In)
        C0 = maximum([C0 interval(sup(f*exp(sqrt(interval(2))*a*In)))]) # we choose C0 as the max over the previous C0 and the supremum of g(In)
    end

    return C0

end

# Allows us to switch between real Fourier series and exponential Fourier series
function build_P_weights(N::Int; box_scale = interval(1.0))
    s2 = sqrt(interval(2))

    # 1D weights for CosFourier (0:N) and SinFourier (1:N)
    w_cos = [interval(1); fill(s2, N)]
    w_sin = fill(s2, N)

    # 2D weights in column-major order (k2 outer, k1 inner)
    p_ee = [box_scale * w_cos[k1 + 1] * w_cos[k2 + 1] for k2 in 0:N for k1 in 0:N]
    p_eo = [box_scale * w_cos[k1 + 1] * w_sin[k2]     for k2 in 1:N for k1 in 0:N]
    p_oe = [box_scale * w_sin[k1]     * w_cos[k2 + 1] for k2 in 0:N for k1 in 1:N]
    p_oo = [box_scale * w_sin[k1]     * w_sin[k2]     for k2 in 1:N for k1 in 1:N]

    return p_ee, p_eo, p_oe, p_oo
end

function _conv_small(u,v,N)
    #Computes u*v only up to order N
    order_u = order(space(u))[1]
    order_v = order(space(v))[1]
    C = Sequence(Fourier(N,frequency(u)[1])⊗Fourier(N,frequency(u)[1]), interval.(complex.(zeros((2N+1)^2))))
    for i₁ ∈ -N:N
        #@show i₁
        for i₂ ∈ -N:N
            Cᵢ = complex(zero(Interval{Float64}))
            @inbounds @simd for j₁ ∈ max(i₁-order_u, -order_v):min(i₁+order_u, order_v)
                @inbounds for j₂ ∈ max(i₂-order_u, -order_v):min(i₂+order_u, order_v)
                    tu = (abs(i₁-j₁),abs(i₂-j₂))
                    tv = (j₁,j₂)
                    Cᵢ += u[tu] * v[tv]
                end
            end
            C[(i₁,i₂)] = Cᵢ
        end
    end
    return C
end

function _conv_small1(u,v,N)
    #Computes u*v only up to order N
    order_u = order(space(u))[1]
    order_v = order(space(v))[1]
    C = Sequence(CosFourier(N,frequency(u)[1])⊗CosFourier(N,frequency(u)[1]), interval.(zeros((N+1)^2)))
    for i₁ ∈ 0:N
        #@show i₁
        for i₂ ∈ 0:N
            Cᵢ = zero(Interval{Float64})
            @inbounds @simd for j₁ ∈ max(i₁-order_u, -order_v):min(i₁+order_u, order_v)
                @inbounds for j₂ ∈ max(i₂-order_u, -order_v):min(i₂+order_u, order_v)
                    tu = (abs(i₁-j₁),abs(i₂-j₂))
                    tv = (abs(j₁),abs(j₂))
                    Cᵢ += u[tu] * v[tv]
                end
            end
            C[(i₁,i₂)] = Cᵢ
        end
    end
    return C 
end

function _conv_small2(u,v,N)
    #Computes u*v only up to order N
    order_u = order(space(u))[1]
    order_v = order(space(v))[1]
    C = Sequence(CosFourier(N,frequency(u)[1])⊗SinFourier(N,frequency(u)[1]), interval.(zeros((N+1)*N)))
    for i₁ ∈ 0:N
        #@show i₁
        for i₂ ∈ 1:N
            Cᵢ = zero(Interval{Float64})
            @inbounds for j₁ ∈ max(i₁-order_u, -order_v):min(i₁+order_u, order_v)
                @inbounds for j₂ ∈ max(i₂-order_u, -order_v):min(i₂+order_u, order_v)
                    if j₂ == 0 
                        continue
                    else
                        tu = (abs(i₁-j₁),abs(i₂-j₂))
                        tv = (abs(j₁),abs(j₂))
                        Cᵢ += u[tu] * v[tv]*exact(sign(j₂))
                    end
                end
            end
            C[(i₁,i₂)] = Cᵢ
        end
    end
    return C
end

function _conv_small3(u,v,N)
    #Computes u*v only up to order N
    order_u = order(space(u))[1]
    order_v = order(space(v))[1]
    C = Sequence(SinFourier(N,frequency(u)[1])⊗CosFourier(N,frequency(u)[1]), interval.(zeros((N+1)*N)))
    for i₁ ∈ 1:N
        #@show i₁
        for i₂ ∈ 0:N
            Cᵢ = zero(Interval{Float64})
            @inbounds for j₁ ∈ max(i₁-order_u, -order_v):min(i₁+order_u, order_v)
                @inbounds for j₂ ∈ max(i₂-order_u, -order_v):min(i₂+order_u, order_v)
                    if j₁ == 0 
                        continue
                    else
                        tu = (abs(i₁-j₁),abs(i₂-j₂))
                        tv = (abs(j₁),abs(j₂))
                        Cᵢ += u[tu] * v[tv]*exact(sign(j₁))
                    end
                end
            end
            C[(i₁,i₂)] = Cᵢ
        end
    end
    return C
end

function _conv_small4(u,v,N)
    #Computes u*v only up to order N
    order_u = order(space(u))[1]
    order_v = order(space(v))[1]
    C = Sequence(SinFourier(N,frequency(u)[1])⊗SinFourier(N,frequency(u)[1]), interval.(zeros(N^2)))
    for i₁ ∈ 1:N
        #@show i₁
        for i₂ ∈ 1:N
            Cᵢ = zero(Interval{Float64})
            @inbounds for j₁ ∈ max(i₁-order_u, -order_v):min(i₁+order_u, order_v)
                @inbounds for j₂ ∈ max(i₂-order_u, -order_v):min(i₂+order_u, order_v)
                    if (j₁ == 0) || (j₂ == 0)
                        continue
                    else
                        tu = (abs(i₁-j₁),abs(i₂-j₂))
                        tv = (abs(j₁),abs(j₂))
                        Cᵢ += u[tu] * v[tv]*exact(sign(j₁))*exact(sign(j₂))
                    end
                end
            end
            C[(i₁,i₂)] = Cᵢ
        end
    end
    return C
end

function computation_b(a,d)
    setprecision(128)
    x = interval(2)*a*d
    b01 = (x+ interval(1) + exp(-x))/(a^2) + exp(-x)*(interval(4)*d + exp(-x)/a) + (interval(2)*exp(interval(1))+interval(1))/(a*(interval(1)-exp(x/interval(2))))*(interval(2)*d+ (interval(1)+exp(-x))/a ) + (interval(2)*exp(interval(1)) +interval(1))^2/(a^2*(interval(1)-exp(-x/interval(2)))^2)
    b02 = interval(2)/a*( (interval(1)+exp(-x))/a + interval(2)*d + exp(-x)*(interval(4)*d + exp(-x)/a) + (interval(2)*exp(interval(1))+interval(1))/(a*(interval(1)-exp(-x/interval(2)))) )

    b0 = interval(4)*b01 + b02

    b10 = interval(2)*d + (interval(1)+exp(-x))/(interval(2)*a) + (interval(2)*d + (interval(1)+exp(-x))/(interval(2)*a))*interval(1)/(interval(1)-exp(-x)) + (interval(4)*exp(interval(1)) + interval(1) + exp(-x))/(interval(2)*a*(interval(1)-exp(-x/interval(2)))^2)
    b11 = (interval(2)*d + interval(1)/a)*interval(8)/(a*(interval(1)-exp(-x)))

    b1 = interval(8)*b10*(interval(2)*d + interval(1)/(interval(2)*a)) + b11

    b2 = interval(2)/a*( (interval(1)+exp(-x))/a  + interval(2)*d + exp(-x)*(interval(4)*d + exp(-x)/a) + (interval(2)*exp(interval(1)) + exp(-x))/(a*(interval(1)-exp(-x/interval(2)))))

    return b0, b1, b2
end

# Checks the conditions of the Radii-Polynomial Theorem (see Section 4).
function CAP(𝒴₀,𝒵₁,𝒵₂)
    if 𝒵₁ > 1
        display("Z₁ is too big")
        return 𝒵₁
    elseif 2𝒴₀*𝒵₂ > (1-𝒵₁)^2
        display("The condition 2𝒴₀*𝒵₂ < (1-𝒵₁)² is not satisfied")
        return 𝒴₀,𝒵₁,𝒵₂
    else
        display("The computer assisted proof was successful!")
        return 𝒴₀,𝒵₁,𝒵₂
    end
end

################### PROOF OF SOLUTION : MAIN CODE #################################################################################################################################################
# Uncomment whichever section whose Theorem you wish to prove.
setprecision(128)
# Unstable Solutions 
N₀ = 77             # number of Fourier modes
N = 42
d = interval(25) ;   # size of the domain = half period of the functions
dbig = interval(big(25))
μ = interval(10.9637)
ν₁ = interval(-11.33)
ν₂ = interval(1)
r₀ = interval(2e-5)
t = -interval(15)
𝐖̄ = load("W_Th_6_1","W")
#=N₀ = 77             # number of Fourier modes 
N = 43
d = interval(22) ;   # size of the domain = half period of the functions
dbig = interval(big(22))
μ = interval(15)
ν₁ = interval(-25)
ν₂ = interval(1)
r₀ = interval(4e-6)
t = -interval(1)
𝐖̄ = load("W_Th_6_2","W")=#
#=N₀ = 68             # number of Fourier modes 
N = 43
d = interval(22) ;   # size of the domain = half period of the functions
dbig = interval(big(22))
μ = interval(15)
ν₁ = interval(-25)
ν₂ = interval(1)
r₀ = interval(5e-5)
t = -interval(1)
𝐖̄ = load("W_Th_6_3","W")=#
#=N₀ = 68             # number of Fourier modes 
N = 43
d = interval(22) ;   # size of the domain = half period of the functions
dbig = interval(big(22))
μ = interval(15)
ν₁ = interval(-25)
ν₂ = interval(1)
r₀ = interval(5e-5)
t = -interval(1)
𝐖̄ = load("W_Th_6_4","W")=#
#=N₀ = 77             # number of Fourier modes 
N = 55
d = interval(25) ;   # size of the domain = half period of the functions
dbig = interval(big(25))
μ = interval(14)
ν₁ = interval(-25)
ν₂ = interval(1)
r₀ = interval(3e-5)
t = -interval(0.6)
𝐖̄ = load("W_Th_6_5","W")=#
#=N₀ = 77             # number of Fourier modes 
N = 42
d = interval(21) ;   # size of the domain = half period of the functions
dbig = interval(big(21))
μ = interval(17)
ν₁ = interval(-10.2)
ν₂ = interval(1)
r₀ = interval(8e-5)
t = -interval(0.25)
𝐖̄ = load("W_Th_6_6","W")=#
#=N₀ = 68             # number of Fourier modes 
N = 40
d = interval(19) ;   # size of the domain = half period of the functions
dbig = interval(big(19))
μ = interval(20)
ν₁ = interval(-11)
ν₂ = interval(1)
r₀ = interval(5e-4)
t = interval(0.6)
𝐖̄ = load("W_Th_6_7","W")=#

# Stable Solutions
#=N₀ = 90             # number of Fourier modes 
N = 43
d = interval(25) ;   # size of the domain = half period of the functions
dbig = interval(big(25))
μ = interval(10.942)
ν₁ = interval(-7.3)
ν₂ = interval(1)
r₀ = interval(6e-5)
t = -interval(1)
𝐖̄ = load("W_Th_6_8","W")=#
#=N₀ = 90             # number of Fourier modes 
N = 52
d = interval(22) ;   # size of the domain = half period of the functions
dbig = interval(big(22))
μ = interval(20)
ν₁ = interval(-9.7211)
ν₂ = interval(1)
r₀ = interval(9e-5)
t = interval(0.6)
𝐖̄ = load("W_Th_6_9","W")=#
setprecision(128)
Ū = J⁻¹_mid(component(𝐖̄,4:7))
fourier0 = Fourier(N₀,π/d) ⊗ Fourier(N₀,π/d)
fourier0_ee = CosFourier(N₀,π/d) ⊗ CosFourier(N₀,π/d)
fourier0_eo = CosFourier(N₀,π/d) ⊗ SinFourier(N₀,π/d)
fourier0_oe = SinFourier(N₀,π/d) ⊗ CosFourier(N₀,π/d)
fourier0_oo = SinFourier(N₀,π/d) ⊗ SinFourier(N₀,π/d)
fourier0_b = fourier0_ee × fourier0_eo × fourier0_oe × fourier0_oo
pfourier0_b = ParameterSpace() × ParameterSpace() × ParameterSpace() × fourier0_b

fourier = Fourier(N,π/d) ⊗ Fourier(N,π/d)
fourier_ee = CosFourier(N,π/d) ⊗ CosFourier(N,π/d)
fourier_eo = CosFourier(N,π/d) ⊗ SinFourier(N,π/d)
fourier_oe = SinFourier(N,π/d) ⊗ CosFourier(N,π/d)
fourier_oo = SinFourier(N,π/d) ⊗ SinFourier(N,π/d)
fourier_b = fourier_ee × fourier_eo × fourier_oe × fourier_oo
pfourier_b = ParameterSpace() × ParameterSpace() × ParameterSpace() × fourier_b
Ū₁_big_nontrace = Sequence(fourier0_ee, interval.(big.(coefficients(component(𝐖̄,4)))))
Ū₂_big_nontrace = Sequence(fourier0_eo, interval.(big.(coefficients(component(𝐖̄,5)))))
Ū₃_big_nontrace = Sequence(fourier0_oe, interval.(big.(coefficients(component(𝐖̄,6)))))
Ū₄_big_nontrace = Sequence(fourier0_oo, interval.(big.(coefficients(component(𝐖̄,7)))))
Ξ₄_nontrace = Sequence(fourier, interval.(coefficients(project(Derivative(1,0)*Ū,Fourier(N,π/mid(d))⊗Fourier(N,π/mid(d))))))
Ξ₅_nontrace = Sequence(fourier, interval.(coefficients(project(Derivative(0,1)*Ū,Fourier(N,π/mid(d))⊗Fourier(N,π/mid(d))))))
Ξ₆_nontrace = Sequence(fourier, interval.(coefficients(_gₖ_coeffs_mid(Ū,N₀,N))))

Ξ₄₁_nontrace,Ξ₄₂_nontrace,Ξ₄₃_nontrace,Ξ₄₄ = eachcomponent(J(Ξ₄_nontrace))
Ξ₅₁_nontrace,Ξ₅₂_nontrace,Ξ₅₃_nontrace,Ξ₅₄ = eachcomponent(J(Ξ₅_nontrace))
Ξ₆₁_nontrace,Ξ₆₂_nontrace,Ξ₆₃_nontrace,Ξ₆₄ = eachcomponent(J(Ξ₆_nontrace))
#################################################   Projection on X⁴₀(ℝ²)   ##################################################################################
# Projection of Ū in X⁴₀(ℝ²) : Ū needs to represent a function in H⁴₀(Ω₀)
# We define S as the trace operator (SU = 0 means that U ∈ X⁴₀(ℝ²)) and Sᵀ as its adjoint
# The operator used in the trace need not be our exact L⁻¹. We use the same as 
# in previous proofs for SH. See [10] for more details.
Lₑₑf,Lₑₒf,Lₒₑf,Lₒₒf = build_L_vector_big(N₀,π/interval(big(70)),interval(big(0.28)))
S = interval.(big.(_trace1(N₀))) ; Sᵀ = S'
Lₑₑf⁻¹ = Matrix(S*(Lₑₑf⁻¹.^2 .*Sᵀ))
b = Matrix(S)*Ū₁_big_nontrace[:]
x = solve_linear_big(Mt,b,128)
Ū₁_big = Ū₁_big_nontrace - Sequence(fourier0_ee, Lₑₑf⁻¹.^2 .*Matrix(Sᵀ)*x)
S = Nothing 
Sᵀ = Nothing 

S = interval.(big.(_trace2(N₀))) ; Sᵀ = S'
Lₑₒf⁻¹ = interval.(big.(ones(length(Lₑₒf))))./Lₑₒf
Mt = Matrix(S*(Lₑₒf⁻¹ .*Sᵀ))
b = Matrix(S)*Ū₂_big_nontrace[:]
x = solve_linear_big(Mt,b,128)
Ū₂_big = Ū₂_big_nontrace - Sequence(fourier0_eo, Lₑₒf⁻¹ .*Matrix(Sᵀ)*x)
S = Nothing 
Sᵀ = Nothing 

S = interval.(big.(_trace3(N₀))) ; Sᵀ = S'
Lₒₑf⁻¹ = interval.(big.(ones(length(Lₒₑf))))./Lₒₑf
Mt = Matrix(S*(Lₒₑf⁻¹ .*Sᵀ))
b = Matrix(S)*Ū₃_big_nontrace[:]
x = solve_linear_big(Mt,b,128)
Ū₃_big = Ū₃_big_nontrace - Sequence(fourier0_oe, Lₒₑf⁻¹ .*Matrix(Sᵀ)*x)
S = Nothing 
Sᵀ = Nothing 

S = interval.(big.(_trace4(N₀))) ; Sᵀ = S'
Lₒₒf⁻¹ = interval.(big.(ones(length(Lₒₒf))))./Lₒₒf
Mt = Matrix(S*(Lₒₒf⁻¹ .*Sᵀ))
b = Matrix(S)*Ū₄_big_nontrace[:]
x = solve_linear_big(Mt,b,128)
Ū₄_big = Ū₄_big_nontrace - Sequence(fourier0_oo, Lₒₒf⁻¹ .*Matrix(Sᵀ)*x)
S = Nothing 
Sᵀ = Nothing 

#Finally we can build the projection of Ū on X⁴₀ 
𝐔̄_big = Sequence(fourier0_b, [coefficients(Ū₁_big) ; coefficients(Ū₂_big) ; coefficients(Ū₃_big) ; coefficients(Ū₄_big)])
𝐔̄_interval = interval.(Float64.(inf.(real(𝐔̄_big)),RoundDown),Float64.(sup.(real(𝐔̄_big)),RoundUp) )
Ū_big = J⁻¹_big(𝐔̄_big)
Ū_interval = J⁻¹(𝐔̄_interval)
𝐖̄_big = Sequence(pfourier0_b, [interval(big(0)) ; interval(big(0)) ; interval(big(0)) ; coefficients(𝐔̄_big)])
𝐖̄_interval = Sequence(pfourier0_b, [interval(0) ; interval(0) ; interval(0) ; coefficients(𝐔̄_interval)])

# Doing trace for Ξ₄,Ξ₅,Ξ₆
Lₑₑ,Lₑₒ,Lₒₑ,Lₒₒ = build_L_vector(N,π/d,μ)
S = interval.((_trace01(N))) ; Sᵀ = S'
Lₑₑ⁻¹ = interval.((ones(length(Lₑₑ))))./Lₑₑ
Mt = Matrix(S*(Lₑₑ⁻¹.*Sᵀ))
b₄ = Matrix(S)*Ξ₄₁_nontrace[:]
b₅ = Matrix(S)*Ξ₅₁_nontrace[:]
b₆ = Matrix(S)*Ξ₆₁_nontrace[:]
x₄ = solve_linear(Mt,b₄)
x₅ = solve_linear(Mt,b₅)
x₆ = solve_linear(Mt,b₆)
Ξ₄₁ = Ξ₄₁_nontrace - Sequence(fourier_ee, Lₑₑ⁻¹.*Matrix(Sᵀ)*x₄)
Ξ₅₁ = Ξ₅₁_nontrace - Sequence(fourier_ee, Lₑₑ⁻¹.*Matrix(Sᵀ)*x₅)
Ξ₆₁ = Ξ₆₁_nontrace - Sequence(fourier_ee, Lₑₑ⁻¹.*Matrix(Sᵀ)*x₆)
S = Nothing 
Sᵀ = Nothing

S = interval.((_trace02(N))) ; Sᵀ = S'
Lₑₒ⁻¹ = interval.((ones(length(Lₑₒ))))./Lₑₒ
Mt = Matrix(S*(Lₑₒ⁻¹.*Sᵀ))
b₄ = Matrix(S)*Ξ₄₂_nontrace[:]
b₅ = Matrix(S)*Ξ₅₂_nontrace[:]
b₆ = Matrix(S)*Ξ₆₂_nontrace[:]
x₄ = solve_linear(Mt,b₄)
x₅ = solve_linear(Mt,b₅)
x₆ = solve_linear(Mt,b₆)
Ξ₄₂ = Ξ₄₂_nontrace - Sequence(fourier_eo, Lₑₒ⁻¹.*Matrix(Sᵀ)*x₄)
Ξ₅₂ = Ξ₅₂_nontrace - Sequence(fourier_eo, Lₑₒ⁻¹.*Matrix(Sᵀ)*x₅)
Ξ₆₂ = Ξ₆₂_nontrace - Sequence(fourier_eo, Lₑₒ⁻¹.*Matrix(Sᵀ)*x₆)
S = Nothing 
Sᵀ = Nothing

S = interval.((_trace03(N))) ; Sᵀ = S'
Lₒₑ⁻¹ = interval.((ones(length(Lₒₑ))))./Lₒₑ
Mt = Matrix(S*(Lₒₑ⁻¹.*Sᵀ))
b₄ = Matrix(S)*Ξ₄₃_nontrace[:]
b₅ = Matrix(S)*Ξ₅₃_nontrace[:]
b₆ = Matrix(S)*Ξ₆₃_nontrace[:]
x₄ = solve_linear(Mt,b₄)
x₅ = solve_linear(Mt,b₅)
x₆ = solve_linear(Mt,b₆)
Ξ₄₃ = Ξ₄₃_nontrace - Sequence(fourier_oe, Lₒₑ⁻¹.*Matrix(Sᵀ)*x₄)
Ξ₅₃ = Ξ₅₃_nontrace - Sequence(fourier_oe, Lₒₑ⁻¹.*Matrix(Sᵀ)*x₅)
Ξ₆₃ = Ξ₆₃_nontrace - Sequence(fourier_oe, Lₒₑ⁻¹.*Matrix(Sᵀ)*x₆)
S = Nothing 
Sᵀ = Nothing

Ξ₄ = J⁻¹(Sequence(fourier_b, [coefficients(Ξ₄₁) ; coefficients(Ξ₄₂) ; coefficients(Ξ₄₃) ; coefficients(Ξ₄₄)]))
Ξ₅ = J⁻¹(Sequence(fourier_b, [coefficients(Ξ₅₁) ; coefficients(Ξ₅₂) ; coefficients(Ξ₅₃) ; coefficients(Ξ₅₄)]))
Ξ₆ = J⁻¹(Sequence(fourier_b, [coefficients(Ξ₆₁) ; coefficients(Ξ₆₂) ; coefficients(Ξ₆₃) ; coefficients(Ξ₆₄)]))
L = build_L_vector_full(N,π/d,μ)
L⁻¹ = interval.(ones(length(L)))./L
Ξ₁ = L⁻¹.*Ξ₄
Ξ₂ = L⁻¹.*Ξ₅
Ξ₃ = L⁻¹.*Ξ₆

Ξ₁₁,Ξ₁₂,Ξ₁₃,Ξ₁₄ = eachcomponent(J(Ξ₁))
Ξ₂₁,Ξ₂₂,Ξ₂₃,Ξ₂₄ = eachcomponent(J(Ξ₂))
Ξ₃₁,Ξ₃₂,Ξ₃₃,Ξ₃₄ = eachcomponent(J(Ξ₃))

# We build the operator L and its inverse L⁻¹. 
Lₑₑ,Lₑₒ,Lₒₑ,Lₒₒ = build_L_vector(N,π/d,μ)
𝐋 = [Lₑₑ ; Lₑₒ ; Lₒₑ ; Lₒₒ]
𝐋̄ = [interval(1) ; interval(1) ; interval(1) ; 𝐋]
𝐋⁻¹ = interval.(ones(length(𝐋)))./𝐋
𝐋̄⁻¹ = [interval(1) ; interval(1) ; interval(1) ; 𝐋⁻¹]

# We define an operator P that help us to switch between the real valued Fourier series and exponential series
# (as the theoretical analysis is done in exponential series)
# For a linear operator 𝐁 between real fourier series, P*𝐁*inv(P) gives the equivalent operator
# on exponential series for the real valued modes (the other modes can be found by computing the orbits of the stored modes)
# In particular, if 𝐁 is diagonal, then P*𝐁*inv(P) = 𝐁
Pₑₑ,Pₑₒ,Pₒₑ,Pₒₒ = interval.(build_P_weights(N))
𝐏 = [Pₑₑ ; Pₑₒ ; Pₒₑ ; Pₒₒ]
𝐏⁻¹ = interval.(ones(length(𝐏)))./𝐏
𝐏̄ = [ interval(1) ; interval(1) ;interval(1) ; 𝐏]
𝐏̄⁻¹ = [interval(1) ; interval(1) ; interval(1) ; 𝐏⁻¹]
# Computation of B and its norm
Ū²_big = Ū_big*Ū_big 
V̄_big = exact(2)*ν₁*Ū_big + exact(3)*ν₂*Ū²_big
V̄_interval = interval.(Float64.(inf.(real(V̄_big)),RoundDown),Float64.(sup.(real(V̄_big)),RoundUp) ) + interval(1im)*interval.(Float64.(inf.(imag(V̄_big)),RoundDown),Float64.(sup.(imag(V̄_big)),RoundUp) )
𝐕̄_interval = J(V̄_interval)
V̄₁_interval,V̄₂_interval,V̄₃_interval,V̄₄_interval = eachcomponent(𝐕̄_interval)
D𝐆 = LinearOperator(fourier_b,fourier_b, interval.(zeros((2N+1)^2,(2N+1)^2)))
project!(component(D𝐆,1,1), project(Multiplication(V̄₁_interval),fourier_ee,fourier_ee,Interval{Float64}))
project!(component(D𝐆,1,2), project(Multiplication(V̄₂_interval),fourier_eo,fourier_ee,Interval{Float64}))
project!(component(D𝐆,1,3), project(Multiplication(V̄₃_interval),fourier_oe,fourier_ee,Interval{Float64}))
project!(component(D𝐆,1,4), project(Multiplication(V̄₄_interval),fourier_oo,fourier_ee,Interval{Float64}))
project!(component(D𝐆,2,1), project(Multiplication(V̄₂_interval),fourier_ee,fourier_eo,Interval{Float64}))
project!(component(D𝐆,2,2), project(Multiplication(V̄₁_interval),fourier_eo,fourier_eo,Interval{Float64}))
project!(component(D𝐆,2,3), project(Multiplication(V̄₄_interval),fourier_oe,fourier_eo,Interval{Float64}))
project!(component(D𝐆,2,4), project(Multiplication(V̄₃_interval),fourier_oo,fourier_eo,Interval{Float64}))
project!(component(D𝐆,3,1), project(Multiplication(V̄₃_interval),fourier_ee,fourier_oe,Interval{Float64}))
project!(component(D𝐆,3,2), project(Multiplication(V̄₄_interval),fourier_eo,fourier_oe,Interval{Float64}))
project!(component(D𝐆,3,3), project(Multiplication(V̄₁_interval),fourier_oe,fourier_oe,Interval{Float64}))
project!(component(D𝐆,3,4), project(Multiplication(V̄₂_interval),fourier_oo,fourier_oe,Interval{Float64}))
project!(component(D𝐆,4,1), project(Multiplication(V̄₄_interval),fourier_ee,fourier_oo,Interval{Float64}))
project!(component(D𝐆,4,2), project(Multiplication(V̄₃_interval),fourier_eo,fourier_oo,Interval{Float64}))
project!(component(D𝐆,4,3), project(Multiplication(V̄₂_interval),fourier_oe,fourier_oo,Interval{Float64}))
project!(component(D𝐆,4,4), project(Multiplication(V̄₁_interval),fourier_oo,fourier_oo,Interval{Float64}))
D𝐆̄𝐋̄⁻¹ = LinearOperator(pfourier_b,pfourier_b, interval.(zeros(dimension(pfourier_b),dimension(pfourier_b))))
project!(component(D𝐆̄𝐋̄⁻¹,4:7,4:7), D𝐆.*𝐋⁻¹')
component(D𝐆̄𝐋̄⁻¹,1,4)[1,:] .= Pₑₑ.^2 .*Ξ₁₁
component(D𝐆̄𝐋̄⁻¹,1,5)[1,:] .= Pₑₒ.^2 .*Ξ₁₂
component(D𝐆̄𝐋̄⁻¹,1,6)[1,:] .= Pₒₑ.^2 .*Ξ₁₃
component(D𝐆̄𝐋̄⁻¹,1,7)[1,:] .= Pₒₒ.^2 .*Ξ₁₄
component(D𝐆̄𝐋̄⁻¹,2,4)[1,:] .= Pₑₑ.^2 .*Ξ₂₁
component(D𝐆̄𝐋̄⁻¹,2,5)[1,:] .= Pₑₒ.^2 .*Ξ₂₂
component(D𝐆̄𝐋̄⁻¹,2,6)[1,:] .= Pₒₑ.^2 .*Ξ₂₃
component(D𝐆̄𝐋̄⁻¹,2,7)[1,:] .= Pₒₒ.^2 .*Ξ₂₄
component(D𝐆̄𝐋̄⁻¹,3,4)[1,:] .= Pₑₑ.^2 .*Ξ₃₁
component(D𝐆̄𝐋̄⁻¹,3,5)[1,:] .= Pₑₒ.^2 .*Ξ₃₂
component(D𝐆̄𝐋̄⁻¹,3,6)[1,:] .= Pₒₑ.^2 .*Ξ₃₃
component(D𝐆̄𝐋̄⁻¹,3,7)[1,:] .= Pₒₒ.^2 .*Ξ₃₄
project!(component(D𝐆̄𝐋̄⁻¹,4,1), Ξ₄₁)
project!(component(D𝐆̄𝐋̄⁻¹,5,1), Ξ₄₂)
project!(component(D𝐆̄𝐋̄⁻¹,6,1), Ξ₄₃)
project!(component(D𝐆̄𝐋̄⁻¹,7,1), Ξ₄₄)
project!(component(D𝐆̄𝐋̄⁻¹,4,2), Ξ₅₁)
project!(component(D𝐆̄𝐋̄⁻¹,5,2), Ξ₅₂)
project!(component(D𝐆̄𝐋̄⁻¹,6,2), Ξ₅₃)
project!(component(D𝐆̄𝐋̄⁻¹,7,2), Ξ₅₄)
project!(component(D𝐆̄𝐋̄⁻¹,4,3), Ξ₆₁)
project!(component(D𝐆̄𝐋̄⁻¹,5,3), Ξ₆₂)
project!(component(D𝐆̄𝐋̄⁻¹,6,3), Ξ₆₃)
project!(component(D𝐆̄𝐋̄⁻¹,7,3), Ξ₆₄)
𝐁̄ = interval.(inv(mid.(UniformScaling(interval(1)) + D𝐆̄𝐋̄⁻¹)))
𝐁̄_adjoint = LinearOperator(pfourier_b,pfourier_b, coefficients(𝐁̄)')
@show norm_B = sqrt(opnorm(LinearOperator(coefficients(𝐏̄.*(𝐁̄*𝐁̄_adjoint).*𝐏̄⁻¹')),2))

Ω₀ = (exact(2)*d)^2
𝐛₄₄ = component(𝐁̄,4:7,4:7)
𝐛₄₄_adjoint = LinearOperator(fourier_b,fourier_b, coefficients(𝐛₄₄)')
@show norm_𝐛₄₄ = sqrt(opnorm(LinearOperator(coefficients(𝐏.*(𝐛₄₄*𝐛₄₄_adjoint).*𝐏⁻¹')),2))

𝐛₁₄ = Sequence(fourier_b, coefficients(component(𝐁̄,1,4:7)')[:])
𝐛₂₄ = Sequence(fourier_b, coefficients(component(𝐁̄,2,4:7)')[:])
𝐛₃₄ = Sequence(fourier_b, coefficients(component(𝐁̄,3,4:7)')[:])
C_𝐁 = sqrt(exact(1)/Ω₀*(norm(𝐛₁₄,2)^2 + norm(𝐛₂₄,2)^2 + norm(𝐛₃₄,2)^2) + max(interval(1),norm_𝐛₄₄)^2)
# ################ 𝒴₀ BOUND ######################################################
# Computation of the 𝒴₀ bound using Lemma 4.1. The estimate is performed similarly.
Lₑₑf,Lₑₒf,Lₒₑf,Lₒₒf = build_L_vector(N₀,π/d,μ)
L_full = build_L_vector_full(N₀,π/d,μ)
𝐋_full = [Lₑₑf ; Lₑₒf ; Lₒₑf ; Lₒₒf]
tail_G = ν₁*Ū_interval^2 + ν₂*Ū_interval^3
G = project(tail_G,fourier)
𝐆 = J(G)
𝐅ᴺ = Sequence(pfourier_b, [interval(0) ; interval(0) ; interval(0) ; project(𝐋_full.*𝐔̄_interval + 𝐆,fourier_b)[:]])
𝒴₀ = sqrt(norm(𝐁̄*𝐅ᴺ,2)^2 + Ω₀*norm(L_full.*(Ū_interval-project(Ū_interval,fourier)) + (tail_G-G),2)^2)
@show 𝒴₀

################################ 𝒵₂ BOUND ######################################################
# Computation of the 𝒵₂ bound defined in Lemma 4.2.
# Computation of the constant κ
κ = sqrt((interval(2)*sqrt(μ) + (interval(1)+μ)*(interval(2)*interval(π) - interval(2)*atan(sqrt(μ))))/(interval(8)*μ^interval(3/2)*(interval(1)+μ)))
𝒵₂ = C_𝐁*(exact(2)*abs(ν₁)*κ/μ + exact(6)*abs(ν₂)*κ^2*sqrt(Ω₀)*norm(Ū_interval,2) + exact(3)*abs(ν₂)*κ^2/μ*r₀)
@show 𝒵₂

################################ 𝒵ᵤ BOUND ######################################################
# Computation of the 𝒵ᵤ bound defined in Lemma 4.5.
a = sqrt(interval(-1) + sqrt(interval(1)+μ))/interval(2)
b = sqrt(interval(2))*a - interval(1im)*sqrt(μ)/(interval(2)*sqrt(interval(2))a)
C₀f = test_bessel_inequality(a,b,μ)

fourierE = CosFourier(4N,π/d)⊗CosFourier(4N, π/d)

setprecision(128)
E₁ = Sequence(fourierE,interval.(big.(zeros((4N+1)^2))))
E₂ = Sequence(fourierE,interval.(big.(zeros((4N+1)^2))))
E₁₂ = Sequence(fourierE,interval.(big.(zeros((4N+1)^2))))

abig = interval(big(mid(a))) 
m1 =4;m2=4;m3=4;
setprecision(128)
for n1 = 1:m1*N
    for n2 = 1:m1*N
        if (n1 <= m3*N)&&(n2 <= m3*N)
            E₁₂[(n1,n2)] = real((interval(big(-1)))^exact(n1)*( (exact(big(1))-exp(-exact(big(4))*abig*dbig))/(exact(big(2))*abig-interval(big(im))*exact(big(n1))*π/dbig) ))*real((interval(big(-1)))^exact(n2)*( (exact(big(1))-exp(-exact(big(4))*abig*dbig))/(exact(big(2))*abig-interval(big(im))*exact(big(n2))*π/dbig) ))  
        end 
    end
    E₁[(n1,0)] = real((interval(big(-1)))^exact(n1)*( (exact(big(1))-exp(-exact(big(4))*abig*dbig))/(exact(big(2))*abig-interval(big(im))*exact(big(n1))*π/dbig) ))*(exact(big(1))-exp(-exact(big(4))*abig*dbig))

    if (n1 <= m3*N)
    E₁₂[(n1,0)] = real((interval(big(-1)))^exact(n1)*( (exact(big(1))-exp(-exact(big(4))*abig*dbig))/(exact(big(2))*abig-interval(big(im))*exact(big(n1))*π/dbig) ))*(exact(big(1))-exp(-exact(big(4))*abig*dbig))/(exact(big(2))*abig) 
    end
end

for n2 = 1:m1*N
    E₂[(0,n2)] = real((interval(big(-1)))^exact(n2)*( (exact(big(1))-exp(-exact(big(4))*abig*dbig))/(exact(big(2))*abig-interval(big(im))*exact(big(n2))*π/dbig) ))*(exact(big(1))-exp(-exact(big(4))*abig*dbig))
    
    if (n2 <= m3*N)
    E₁₂[(0,n2)] = real((interval(big(-1)))^exact(n2)*( (exact(big(1))-exp(-exact(big(4))*abig*dbig))/(exact(big(2))*abig-interval(big(im))*exact(big(n2))*π/dbig) ))*(exact(big(1))-exp(-exact(big(4))*abig*dbig))/(exact(big(2))*abig) 
    end
end

E₁[(0,0)] = exact(big(1))/(exact(big(2))*abig)*(exact(big(1))-exp(-exact(big(4))*abig*dbig)); E₁ = E₁/(exact(big(2))*dbig) ;
E₂[(0,0)] = exact(big(1))/(exact(big(2))*abig)*(exact(big(1))-exp(-exact(big(4))*abig*dbig)); E₂ = E₂/(exact(big(2))*dbig) ; 
E₁₂[(0,0)] = exact(big(1))/(exact(big(4))*abig^2)*(exact(big(1))-exp(-exact(big(4))*abig*dbig)) ; E₁₂ = E₁₂/(exact(big(4))*dbig^2)

setprecision(128)
# Computes a larger operator to convert from real to exponential since inner products will be of size 2N.
P₂ₑₑ,P₂ₑₒ,P₂ₒₑ,P₂ₒₒ = build_P_weights(2N)
#Inner Products
V̄ᴺ_big = project(V̄_big,Fourier(2N,π/d)⊗Fourier(2N,π/d))
E₁V̄ᴺ = _conv_small(E₁,V̄ᴺ_big,2N)
E₂V̄ᴺ = _conv_small(E₂,V̄ᴺ_big,2N)
𝒵ᵤ₁² = C₀f^2*Ω₀/a^2*abs(coefficients(V̄ᴺ_big)'*coefficients((E₁V̄ᴺ + E₂V̄ᴺ)))
@show 𝒵ᵤ₁²

V₁ᴺ,V₂ᴺ,V₃ᴺ,V₄ᴺ = eachcomponent(J_big(V̄ᴺ_big))
E₁V₁ = _conv_small1(E₁,V₁ᴺ,2N)
E₂V₁ = _conv_small1(E₂,V₁ᴺ,2N)
𝒵ᵤ₁₁² = C₀f^2*Ω₀/a^2*abs(coefficients(P₂ₑₑ.*V₁ᴺ)'*coefficients(P₂ₑₑ.*(E₁V₁+E₂V₁)))
@show 𝒵ᵤ₁₁²

E₁V₂ = _conv_small2(E₁,V₂ᴺ,2N)
E₂V₂ = _conv_small2(E₂,V₂ᴺ,2N)
𝒵ᵤ₁₂² = C₀f^2*Ω₀/a^2*abs(coefficients(P₂ₑₒ.*V₂ᴺ)'*coefficients(P₂ₑₒ.*(E₁V₂+E₂V₂)))
@show 𝒵ᵤ₁₂²

E₁V₃ = _conv_small3(E₁,V₃ᴺ,2N)
E₂V₃ = _conv_small3(E₂,V₃ᴺ,2N)
𝒵ᵤ₁₃² = C₀f^2*Ω₀/a^2*abs(coefficients(P₂ₒₑ.*V₃ᴺ)'*coefficients(P₂ₒₑ.*(E₁V₃+E₂V₃)))
@show 𝒵ᵤ₁₃²

E₁V₄ = _conv_small4(E₁,V₄ᴺ,2N)
E₂V₄ = _conv_small4(E₂,V₄ᴺ,2N)
𝒵ᵤ₁₄² = C₀f^2*Ω₀/a^2*abs(coefficients(P₂ₒₒ.*V₄ᴺ)'*coefficients(P₂ₒₒ.*(E₁V₄+E₂V₄)))
@show 𝒵ᵤ₁₄²

C₁d, C₁₂d, C₂d = computation_b(abig,dbig) 
print("𝒵ᵤ₂ time")

E₁₂V₁ = _conv_small1(E₁₂,V₁ᴺ,2N)
E₁₂V₂ = _conv_small2(E₁₂,V₂ᴺ,2N)
E₁₂V₃ = _conv_small3(E₁₂,V₃ᴺ,2N)
E₁₂V₄ = _conv_small4(E₁₂,V₄ᴺ,2N)
𝒵ᵤ₂₁ = sqrt((𝒵ᵤ₁₁² + C₀f^2*Ω₀*abs(coefficients(P₂ₑₑ.*V₁ᴺ)'*coefficients(P₂ₑₑ.*(exp(-interval(big(2))*abig*dbig)*C₁d*E₁V₁ + C₁₂d*E₁₂V₁ + exp(-interval(big(2))*abig*dbig)*C₂d*E₂V₁)))))
𝒵ᵤ₂₂ = sqrt((𝒵ᵤ₁₂² + C₀f^2*Ω₀*abs(coefficients(P₂ₑₒ.*V₂ᴺ)'*coefficients(P₂ₑₒ.*(exp(-interval(big(2))*abig*dbig)*C₁d*E₁V₂ + C₁₂d*E₁₂V₂ + exp(-interval(big(2))*abig*dbig)*C₂d*E₂V₂)))))
𝒵ᵤ₂₃ = sqrt((𝒵ᵤ₁₃² + C₀f^2*Ω₀*abs(coefficients(P₂ₒₑ.*V₃ᴺ)'*coefficients(P₂ₒₑ.*(exp(-interval(big(2))*abig*dbig)*C₁d*E₁V₃ + C₁₂d*E₁₂V₃ + exp(-interval(big(2))*abig*dbig)*C₂d*E₂V₃)))))
𝒵ᵤ₂₄ = sqrt((𝒵ᵤ₁₄² + C₀f^2*Ω₀*abs(coefficients(P₂ₒₒ.*V₄ᴺ)'*coefficients(P₂ₒₒ.*(exp(-interval(big(2))*abig*dbig)*C₁d*E₁V₄ + C₁₂d*E₁₂V₄ + exp(-interval(big(2))*abig*dbig)*C₂d*E₂V₄)))))


𝒵ᵤ₂² = (𝒵ᵤ₂₁ + 𝒵ᵤ₂₂ + 𝒵ᵤ₂₃ + 𝒵ᵤ₂₄)^2

𝒵ᵤ = C_𝐁*sqrt(𝒵ᵤ₁² + 𝒵ᵤ₂²)
@show 𝒵ᵤ

################################ Z₁ BOUND ######################################################
# Computation of the Z₁ bound defined in Lemma 4.4.
lₙ = (exact(1)-(interval(N+1)*(π)/d)^2)^2+μ
V̄ᴺ_interval = project(V̄_interval,Fourier(2N,π/d)⊗Fourier(2N,π/d))
𝐌ᴺ = UniformScaling(interval(1)) + D𝐆̄𝐋̄⁻¹
𝐌_adjoint = LinearOperator(pfourier_b,pfourier_b,coefficients(𝐌ᴺ)') 

M₂ = (UniformScaling(interval(1)) - 𝐁̄*𝐌ᴺ)*(UniformScaling(interval(1))-𝐌_adjoint*𝐁̄_adjoint)
Z₁₁ = sqrt(opnorm(LinearOperator(coefficients(𝐏̄.*M₂.*𝐏̄⁻¹')),2))
@show Z₁₁
V̄ᴺ² = V̄ᴺ_interval^2 
V̄ᴺ²₁,V̄ᴺ²₂,V̄ᴺ²₃,V̄ᴺ²₄ = eachcomponent(J(V̄ᴺ²))
𝐕̄ᴺ² = LinearOperator(fourier_b,fourier_b,interval.(zeros((2N+1)^2,(2N+1)^2)))
project!(component(𝐕̄ᴺ²,1,1), project(Multiplication(V̄ᴺ²₁),fourier_ee,fourier_ee,Interval{Float64}))
project!(component(𝐕̄ᴺ²,1,2), project(Multiplication(V̄ᴺ²₂),fourier_eo,fourier_ee,Interval{Float64}))
project!(component(𝐕̄ᴺ²,1,3), project(Multiplication(V̄ᴺ²₃),fourier_oe,fourier_ee,Interval{Float64}))
project!(component(𝐕̄ᴺ²,1,4), project(Multiplication(V̄ᴺ²₄),fourier_oo,fourier_ee,Interval{Float64}))
project!(component(𝐕̄ᴺ²,2,1), project(Multiplication(V̄ᴺ²₂),fourier_ee,fourier_eo,Interval{Float64}))
project!(component(𝐕̄ᴺ²,2,2), project(Multiplication(V̄ᴺ²₁),fourier_eo,fourier_eo,Interval{Float64}))
project!(component(𝐕̄ᴺ²,2,3), project(Multiplication(V̄ᴺ²₄),fourier_oe,fourier_eo,Interval{Float64}))
project!(component(𝐕̄ᴺ²,2,4), project(Multiplication(V̄ᴺ²₃),fourier_oo,fourier_eo,Interval{Float64}))
project!(component(𝐕̄ᴺ²,3,1), project(Multiplication(V̄ᴺ²₃),fourier_ee,fourier_oe,Interval{Float64}))
project!(component(𝐕̄ᴺ²,3,2), project(Multiplication(V̄ᴺ²₄),fourier_eo,fourier_oe,Interval{Float64}))
project!(component(𝐕̄ᴺ²,3,3), project(Multiplication(V̄ᴺ²₁),fourier_oe,fourier_oe,Interval{Float64}))
project!(component(𝐕̄ᴺ²,3,4), project(Multiplication(V̄ᴺ²₂),fourier_oo,fourier_oe,Interval{Float64}))
project!(component(𝐕̄ᴺ²,4,1), project(Multiplication(V̄ᴺ²₄),fourier_ee,fourier_oo,Interval{Float64}))
project!(component(𝐕̄ᴺ²,4,2), project(Multiplication(V̄ᴺ²₃),fourier_eo,fourier_oo,Interval{Float64}))
project!(component(𝐕̄ᴺ²,4,3), project(Multiplication(V̄ᴺ²₂),fourier_oe,fourier_oo,Interval{Float64}))
project!(component(𝐕̄ᴺ²,4,4), project(Multiplication(V̄ᴺ²₁),fourier_oo,fourier_oo,Interval{Float64}))

V0DGdif = 𝐕̄ᴺ² - D𝐆^2
M₁ = 𝐋⁻¹.*V0DGdif.*𝐋⁻¹' 
Z₁₃ = sqrt(opnorm(LinearOperator(coefficients(𝐏.*M₁.*𝐏⁻¹')),2))
@show Z₁₃
projected_difference = LinearOperator(pfourier_b,pfourier_b, interval.(zeros(dimension(pfourier_b),dimension(pfourier_b))))
project!(component(projected_difference,4:7,4:7),V0DGdif)
M₃ = 𝐁̄*projected_difference*𝐁̄_adjoint
Z₁₂ = interval(1)/lₙ*sqrt(opnorm(LinearOperator(coefficients(𝐏̄.*M₃.*𝐏̄⁻¹')),2))
@show Z₁₂
Z₁ = φ(Z₁₁,Z₁₂,Z₁₃,norm(V̄ᴺ_interval,1)/lₙ)
𝒵₁ = Z₁ + 𝒵ᵤ + C_𝐁*norm(V̄ᴺ_interval - V̄_interval,1)
@show 𝒵₁

#Perform the Computer Assisted Proof of the Pattern
r_min = ((interval(1) - 𝒵₁ - sqrt((interval(1) - 𝒵₁)^2 - interval(2)*𝒴₀*𝒵₂))/𝒵₂)
r_max = ((interval(1) - 𝒵₁ + sqrt((interval(1) - 𝒵₁)^2 - interval(2)*𝒴₀*𝒵₂))/𝒵₂)
CAP(sup(𝒴₀),sup(𝒵₁),sup(𝒵₂))

################################ Vanishing of the Unfolding Parameters ################################
# Rigorously computes the Fourier coefficients gₖ from Proposition B.3.
function _gₖ_coeffs(Ū,N₀,K)
    ∂_θŪ = Sequence(Fourier(K,frequency(Ū)[1])⊗Fourier(K,frequency(Ū)[1]), complex.(interval.(zeros((2K+1)^2))))
    for k₁ = -K:K 
        for k₂ = -K:K 
            for n₁ = -N₀:(k₁-1)
                ∂_θŪ[(k₁,k₂)] += exact(k₂)*(interval(-1)^interval(n₁-k₁)*Ū[(n₁,k₂)])/interval(n₁-k₁)
            end
            for n₁ = (k₁+1):N₀
                ∂_θŪ[(k₁,k₂)] += exact(k₂)*(interval(-1)^interval(n₁-k₁)*Ū[(n₁,k₂)])/interval(n₁-k₁)
            end
            for n₂ = -N₀:(k₂-1)
                ∂_θŪ[(k₁,k₂)] -= exact(k₁)*(interval(-1)^interval(n₂-k₂)*Ū[(k₁,n₂)])/interval(n₂-k₂)
            end
            for n₂ = (k₂+1):N₀
                ∂_θŪ[(k₁,k₂)] -= exact(k₁)*(interval(-1)^interval(n₂-k₂)*Ū[(k₁,n₂)])/interval(n₂-k₂)
            end
        end
    end
    return ∂_θŪ
end

# Value of r0 that gave a successful proof.
r0 = interval(Float64(inf(r_min),RoundDown))
_det(M) = M[1,1]*(M[2,2]*M[3,3]-M[3,2]*M[2,3]) - M[1,2]*(M[2,1]*M[3,3] - M[3,1]*M[2,3]) + M[1,3]*(M[2,1]*M[3,2] - M[3,1]*M[2,2])
κ₁ = sqrt(interval(3))*(exact(2) + sqrt(exact(4)+exact(3)*μ))/(exact(4)*μ*sqrt(exact(1)+sqrt(exact(4)+exact(3)*μ)))
κ₂ = κ₁ 
κ₃ = sqrt(interval(2))*d*sqrt(κ₁^2 + κ₂^2)
∂ₓ₁Ūᴺ = project(Derivative(1,0)*Ū_interval,fourier)
∂ₓ₂Ūᴺ = project(Derivative(0,1)*Ū_interval,fourier)
∂_θŪᴺ = _gₖ_coeffs(Ū_interval,N₀,N)
M₀ = getindex.(coefficients.([Ξ₄'*∂ₓ₁Ūᴺ Ξ₅'*∂ₓ₁Ūᴺ Ξ₆'*∂ₓ₁Ūᴺ ; Ξ₄'*∂ₓ₂Ūᴺ Ξ₅'*∂ₓ₂Ūᴺ Ξ₆'*∂ₓ₂Ūᴺ ; Ξ₄'*∂_θŪᴺ Ξ₅'*∂_θŪᴺ Ξ₆'*∂_θŪᴺ]),1)
M_ϵ = [κ₁*norm(Ξ₄,2) κ₁*norm(Ξ₅,2) κ₁*norm(Ξ₆,2) ; κ₂*norm(Ξ₄,2) κ₂*norm(Ξ₅,2) κ₂*norm(Ξ₆,2) ; κ₃*norm(Ξ₄,2) κ₃*norm(Ξ₅,2) κ₃*norm(Ξ₆,2)]
M = Ω₀*M₀ + sqrt(Ω₀)*r0*M_ϵ*interval(-1,1)
_det_condition = real(_det(M))
if (inf(_det_condition) > 0) || (sup(_det_condition) < 0)
    print("The unfolding parameters are 0, and the proof is successful")
else
    print("The unfolding parameters might be non-zero, we cannot conclude that we have a zero of the original map.")
end


################################ (In)stability ################################
# Check the number of positive eigenvalues for (in)stability.
function _number_positive_eigvals(S,ϵ_max,t)
    k = 1
    nDF = 0 # number of eigenvalues of DF with positive real part
    Sdiag = diag(coefficients(S))
    l = length(Sdiag)
    for k = 1:l 
        if inf(real(Sdiag[k])- ϵ_max*abs(Sdiag[k]+t) ) > 0
            k += 1
            nDF += 1
        end
    end
    display("Number of eigenvalues of DF with striclty positive real part: $nDF")
    return nDF 
end

##### now we verify that the rest of the disks is disjoint from the disks associated with eigenvalues with postitive real part
function _verify_disjoint(S,ϵ_max,t)
    nDF = _number_positive_eigvals(S,ϵ_max,t)
    k = nDF + 1
    Sd = reverse(diag(coefficients(S)))
    for j = 1:k-1
        for n = k:length(Sd)
            if sup(abs(Sd[j]-Sd[n])) <= inf(ϵ_max*abs(t+Sd[j]) + ϵ_max*abs(t+Sd[n]))
                display("The disks are not disjoint, proof of stability is inconclusive")
                return Nan
            end
        end
    end
    display("The disks are disjoint")
end

# Ensures that no other disks cross 0 than the three we know to be 0 theoretically.
function _cross_check(S,ϵ_max,t)
    nDF = 0 
    Sd = diag(coefficients(S))
    for j = 1:length(Sd)
        if sup(abs(Sd[j])) < inf(ϵ_max*abs(t+Sd[j]))
            @show Sd[j]
            nDF += 1
        end
    end
    
    if nDF == 3 
        display("There is only three zero eigenvalues !")
        #### we know that 0 is an eigenvalue of order three, so we know that nDF will be at least 3
        
    else
    display("There is at least four zero eigenvalues, proof is inconclusive")
            return Nan
    end
end

function _compute_C̃₀f(δ₀,λₘₐₓ)
    C̃₀f = interval(0) 
    Δⱼ = 0.1
    ks = -sup(δ₀)
    while ks < sup(λₘₐₓ)
        ti = interval(ks,ks+Δⱼ)
        C̃₀f = max(C̃₀f,test_bessel_inequality(_a(ti),_b(ti),μ+ti))
        ks = ks + Δⱼ 
    end
    return C̃₀f 
end
δ₀ = interval(0.1)
δ = μ - δ₀
λₘₐₓ = norm(V̄_interval,1) + exact(2)*abs(ν₁)*κ*r0 + exact(3)*abs(ν₂)*κ*r0*(exact(2)*norm(Ū_interval,1) + κ*r0) - μ

minus_D𝐅 = -LinearOperator(fourier_b,fourier_b, Matrix(Diagonal(𝐋))) - D𝐆
# Efficient process for building 𝐏ᴺ using symmetrized matrices.
A  = Matrix{Float64}(coefficients(mid.(minus_D𝐅)))   
s  = mid.(𝐏)            
S  = (s .* A) ./ s'      
@show norm(S - S', Inf)  
E  = eigen(Symmetric((S + S') / 2))
𝐏ᴺ    = LinearOperator(fourier_b, fourier_b, interval.(E.vectors ./ s))    # W^{-1/2} Q
𝐏ᴺ_inv = LinearOperator(fourier_b, fourier_b, interval.(E.vectors' .* s'))  # Qᵀ W^{1/2}

𝐃 = 𝐏ᴺ_inv*minus_D𝐅*𝐏ᴺ
𝐒 = LinearOperator(fourier_b,fourier_b, Matrix(Diagonal(diag(coefficients(𝐃)))))
𝐑 = 𝐃 - 𝐒

# Computation of the Q₁ⱼ bounds for j = 1,2,3,4
𝒦₁ = exact(1) + opnorm(LinearOperator(coefficients(𝐏.*(UniformScaling(interval(1)) - 𝐏ᴺ_inv*𝐏ᴺ).*𝐏⁻¹')),2)*opnorm(LinearOperator(coefficients(𝐏.*𝐏ᴺ.*𝐏⁻¹')),2)/(exact(1) - opnorm(LinearOperator(coefficients(𝐏.*(UniformScaling(interval(1)) - 𝐏ᴺ_inv*𝐏ᴺ).*𝐏⁻¹')),2))
𝒦₂ = exact(1)/((exact(1)-(interval(N+1)*π/d)^2)^2 + μ - δ₀) 
M₄ = LinearOperator(fourier_b,fourier_b, coefficients(𝐏ᴺ)')*V0DGdif*𝐏ᴺ
𝐒_tI_inv = LinearOperator(fourier_b,fourier_b, Matrix(Diagonal(interval(1) ./diag(coefficients(𝐒 + t*UniformScaling(interval(1)))))))
Q₁₁ = 𝒦₂*sqrt(opnorm(LinearOperator(coefficients(𝐏.*M₄.*𝐏⁻¹')),1))
Q₁₂ = 𝒦₂*norm(V̄ᴺ_interval,1)
Q₁₃ = 𝒦₁*opnorm(LinearOperator(𝐏.*coefficients(𝐒_tI_inv*𝐑).*𝐏⁻¹'),2)
Q₁₄ = 𝒦₁*sqrt(opnorm(LinearOperator(𝐏.*coefficients(𝐒_tI_inv*𝐏ᴺ_inv*V0DGdif*LinearOperator(fourier_b,fourier_b, coefficients(𝐏ᴺ_inv)')*LinearOperator(fourier_b,fourier_b, coefficients(𝐒_tI_inv)')).*𝐏⁻¹'),2))

# Computing 𝒞ⱼ for j = 1,2.
𝒞₁ = κ/(μ - δ₀)*(max(exact(2)*abs(ν₁),norm(V̄ᴺ_interval,1)) + exact(3)*abs(ν₂)*κ*r0) + exact(1)/((μ-δ₀)*r0)*norm(V̄ᴺ_interval - V̄_interval,1)
𝒞₂ = 𝒦₁*𝒞₁

# Computation of the 𝒬ᵤⱼ bounds for j = 1,2,3
ã = sqrt(interval(-1) + sqrt(interval(1)+μ - δ₀))/interval(2)
_a(υ) = sqrt(interval(-1) + sqrt(interval(1) + μ + υ))/interval(2)
_b(υ) = sqrt(interval(2))*_a(υ) - interval(1im)*sqrt(μ+υ)/(interval(2)*sqrt(interval(2))_a(υ))

C̃₀f = _compute_C̃₀f(δ₀,λₘₐₓ) 
Ẽ₁ = Sequence(fourierE,interval.(big.(zeros((4N+1)^2))))
Ẽ₂ = Sequence(fourierE,interval.(big.(zeros((4N+1)^2))))
Ẽ₁₂ = Sequence(fourierE,interval.(big.(zeros((4N+1)^2))))

ãbig = interval(big(mid(ã))) 
m1 =4;m2=4;m3=4;
setprecision(128)
for n1 = 1:m1*N
    for n2 = 1:m1*N
        if (n1 <= m3*N)&&(n2 <= m3*N)
            Ẽ₁₂[(n1,n2)] = real((interval(big(-1)))^exact(n1)*( (exact(big(1))-exp(-exact(big(4))*ãbig*dbig))/(exact(big(2))*ãbig-interval(big(im))*exact(big(n1))*π/dbig) ))*real((interval(big(-1)))^exact(n2)*( (exact(big(1))-exp(-exact(big(4))*ãbig*dbig))/(exact(big(2))*ãbig-interval(big(im))*exact(big(n2))*π/dbig) ))  
        end 
    end
    Ẽ₁[(n1,0)] = real((interval(big(-1)))^exact(n1)*( (exact(big(1))-exp(-exact(big(4))*ãbig*dbig))/(exact(big(2))*ãbig-interval(big(im))*exact(big(n1))*π/dbig) ))*(exact(big(1))-exp(-exact(big(4))*ãbig*dbig))

    if (n1 <= m3*N)
    Ẽ₁₂[(n1,0)] = real((interval(big(-1)))^exact(n1)*( (exact(big(1))-exp(-exact(big(4))*ãbig*dbig))/(exact(big(2))*ãbig-interval(big(im))*exact(big(n1))*π/dbig) ))*(exact(big(1))-exp(-exact(big(4))*ãbig*dbig))/(exact(big(2))*ãbig) 
    end
end

for n2 = 1:m1*N
    Ẽ₂[(0,n2)] = real((interval(big(-1)))^exact(n2)*( (exact(big(1))-exp(-exact(big(4))*ãbig*dbig))/(exact(big(2))*ãbig-interval(big(im))*exact(big(n2))*π/dbig) ))*(exact(big(1))-exp(-exact(big(4))*ãbig*dbig))
    
    if (n2 <= m3*N)
    Ẽ₁₂[(0,n2)] = real((interval(big(-1)))^exact(n2)*( (exact(big(1))-exp(-exact(big(4))*ãbig*dbig))/(exact(big(2))*ãbig-interval(big(im))*exact(big(n2))*π/dbig) ))*(exact(big(1))-exp(-exact(big(4))*ãbig*dbig))/(exact(big(2))*ãbig) 
    end
end

Ẽ₁[(0,0)] = exact(big(1))/(exact(big(2))*ãbig)*(exact(big(1))-exp(-exact(big(4))*ãbig*dbig)); Ẽ₁ = Ẽ₁/(exact(big(2))*dbig) ;
Ẽ₂[(0,0)] = exact(big(1))/(exact(big(2))*ãbig)*(exact(big(1))-exp(-exact(big(4))*ãbig*dbig)); Ẽ₂ = Ẽ₂/(exact(big(2))*dbig) ; 
Ẽ₁₂[(0,0)] = exact(big(1))/(exact(big(4))*ãbig^2)*(exact(big(1))-exp(-exact(big(4))*ãbig*dbig)) ; Ẽ₁₂ = Ẽ₁₂/(exact(big(4))*dbig^2)

setprecision(128)
#Inner Products
Ẽ₁V̄ᴺ = _conv_small(Ẽ₁,V̄ᴺ_big,2N)
Ẽ₂V̄ᴺ = _conv_small(Ẽ₂,V̄ᴺ_big,2N)
𝒬ᵤ₁ = C̃₀f*sqrt(Ω₀)/ã*sqrt(abs(coefficients(V̄ᴺ_big)'*coefficients((Ẽ₁V̄ᴺ + Ẽ₂V̄ᴺ))))
@show 𝒬ᵤ₁

Ẽ₁V₁ = _conv_small1(Ẽ₁,V₁ᴺ,2N)
Ẽ₂V₁ = _conv_small1(Ẽ₂,V₁ᴺ,2N)
𝒬ᵤ₁₁² = C̃₀f^2*Ω₀/ã^2*abs(coefficients(P₂ₑₑ.*V₁ᴺ)'*coefficients(P₂ₑₑ.*(Ẽ₁V₁+Ẽ₂V₁)))
@show 𝒬ᵤ₁₁²

Ẽ₁V₂ = _conv_small2(Ẽ₁,V₂ᴺ,2N)
Ẽ₂V₂ = _conv_small2(Ẽ₂,V₂ᴺ,2N)
𝒬ᵤ₁₂² = C̃₀f^2*Ω₀/ã^2*abs(coefficients(P₂ₑₒ.*V₂ᴺ)'*coefficients(P₂ₑₒ.*(Ẽ₁V₂+Ẽ₂V₂)))
@show 𝒬ᵤ₁₂²

Ẽ₁V₃ = _conv_small3(Ẽ₁,V₃ᴺ,2N)
Ẽ₂V₃ = _conv_small3(Ẽ₂,V₃ᴺ,2N)
𝒬ᵤ₁₃² = C̃₀f^2*Ω₀/ã^2*abs(coefficients(P₂ₒₑ.*V₃ᴺ)'*coefficients(P₂ₒₑ.*(Ẽ₁V₃+Ẽ₂V₃)))
@show 𝒬ᵤ₁₃²

Ẽ₁V₄ = _conv_small4(Ẽ₁,V₄ᴺ,2N)
Ẽ₂V₄ = _conv_small4(Ẽ₂,V₄ᴺ,2N)
𝒬ᵤ₁₄² = C̃₀f^2*Ω₀/ã^2*abs(coefficients(P₂ₒₒ.*V₄ᴺ)'*coefficients(P₂ₒₒ.*(Ẽ₁V₄+Ẽ₂V₄)))
@show 𝒬ᵤ₁₄²

C̃₁d, C̃₁₂d, C̃₂d = computation_b(ãbig,dbig) 
print("𝒬ᵤ₂ time")

Ẽ₁₂V₁ = _conv_small1(Ẽ₁₂,V₁ᴺ,2N)
Ẽ₁₂V₂ = _conv_small2(Ẽ₁₂,V₂ᴺ,2N)
Ẽ₁₂V₃ = _conv_small3(Ẽ₁₂,V₃ᴺ,2N)
Ẽ₁₂V₄ = _conv_small4(Ẽ₁₂,V₄ᴺ,2N)
𝒬ᵤ₂₁ = sqrt((𝒬ᵤ₁₁² + C̃₀f^2*Ω₀*abs(coefficients(P₂ₑₑ.*V₁ᴺ)'*coefficients(P₂ₑₑ.*(exp(-interval(big(2))*ãbig*dbig)*C̃₁d*Ẽ₁V₁ + C̃₁₂d*Ẽ₁₂V₁ + exp(-interval(big(2))*ãbig*dbig)*C̃₂d*Ẽ₂V₁)))))
𝒬ᵤ₂₂ = sqrt((𝒬ᵤ₁₂² + C̃₀f^2*Ω₀*abs(coefficients(P₂ₑₒ.*V₂ᴺ)'*coefficients(P₂ₑₒ.*(exp(-interval(big(2))*ãbig*dbig)*C̃₁d*Ẽ₁V₂ + C̃₁₂d*Ẽ₁₂V₂ + exp(-interval(big(2))*ãbig*dbig)*C̃₂d*Ẽ₂V₂)))))
𝒬ᵤ₂₃ = sqrt((𝒬ᵤ₁₃² + C̃₀f^2*Ω₀*abs(coefficients(P₂ₒₑ.*V₃ᴺ)'*coefficients(P₂ₒₑ.*(exp(-interval(big(2))*ãbig*dbig)*C̃₁d*Ẽ₁V₃ + C̃₁₂d*Ẽ₁₂V₃ + exp(-interval(big(2))*ãbig*dbig)*C̃₂d*Ẽ₂V₃)))))
𝒬ᵤ₂₄ = sqrt((𝒬ᵤ₁₄² + C̃₀f^2*Ω₀*abs(coefficients(P₂ₒₒ.*V₄ᴺ)'*coefficients(P₂ₒₒ.*(exp(-interval(big(2))*ãbig*dbig)*C̃₁d*Ẽ₁V₄ + C̃₁₂d*Ẽ₁₂V₄ + exp(-interval(big(2))*ãbig*dbig)*C̃₂d*Ẽ₂V₄)))))


𝒬ᵤ₂ = 𝒬ᵤ₂₁ + 𝒬ᵤ₂₂ + 𝒬ᵤ₂₃ + 𝒬ᵤ₂₄
@show 𝒬ᵤ₂
𝒬ᵤ₃ = 𝒦₁*𝒬ᵤ₂
@show 𝒬ᵤ₃

######### Computation of ϵ
@show sup(𝒞₁*r0) < 1 
norm_𝐏ᴺ = opnorm(LinearOperator(𝐏.*coefficients(UniformScaling(interval(1)) - 𝐏ᴺ_inv*𝐏ᴺ).*𝐏⁻¹'),2)*opnorm(LinearOperator(𝐏.*coefficients(𝐏ᴺ_inv).*𝐏⁻¹'),2)
ρ₁ = (𝒬ᵤ₁ + 𝒞₁*r0)/(exact(1)-𝒞₁*r0)
@show inf(exact(1) - Q₁₂ - 𝒬ᵤ₂ - sqrt(exact(1)+ρ₁^2)*𝒞₁*r0) > 0
ρ₂ = (Q₁₁ + (𝒬ᵤ₂ + sqrt(exact(1)+ρ₁^2)*𝒞₁*r0)*norm_𝐏ᴺ)/(exact(1) - Q₁₂ - 𝒬ᵤ₂ - sqrt(exact(1)+ρ₁^2)*𝒞₁*r0)

ϵ_∞ = (Q₁₃ + Q₁₄*ρ₂ + (𝒬ᵤ₃ + 𝒞₂*r0*sqrt(exact(1)+ρ₁^2))*(norm_𝐏ᴺ + ρ₂))
ϵ_p = (Q₁₃ + Q₁₄*(Q₁₁+exact(2)*𝒬ᵤ₂*norm_𝐏ᴺ)/(exact(1)-Q₁₂-exact(2)*𝒬ᵤ₂) + exact(2)*𝒬ᵤ₃*(norm_𝐏ᴺ + (Q₁₁+exact(2)*𝒬ᵤ₂*norm_𝐏ᴺ)/(exact(1)-Q₁₂-exact(2)*𝒬ᵤ₂)))
ϵ_max = max(ϵ_∞,ϵ_p)

_number_positive_eigvals(𝐒,ϵ_max,t)
_verify_disjoint(𝐒,ϵ_max,t)
_cross_check(𝐒,ϵ_max,t)
