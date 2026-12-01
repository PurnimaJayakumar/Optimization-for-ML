function alpha = wolfe(X, y, N, lambda, theta, grad)

Ridge_Cost = @(theta) ...
    1/(2*N)*(X*theta-y)'*(X*theta-y) + lambda/2*theta'*theta;

Ridge_Grad = @(theta) ...
    1/N*X'*(X*theta-y) + lambda*theta;

c1 = 1e-4;
c2 = 0.9;
rho = 0.5;

d = -grad;
alpha = 1;

while true

    theta_new = theta + alpha*d;

    armijo = Ridge_Cost(theta_new) <= ...
        Ridge_Cost(theta) + c1*alpha*(grad'*d);

    curvature = abs(Ridge_Grad(theta_new)'*d) <= ...
        c2*abs(grad'*d);

    if armijo && curvature
        break
    end

    alpha = rho*alpha;

end

end