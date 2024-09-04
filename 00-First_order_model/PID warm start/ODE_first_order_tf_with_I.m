function dYdt = ODE_first_order_tf_with_I(t,y,param,a,SP)
    % y is the output of the transfer function model
    dIntdt = SP - y(1); % feedback error = the derivative of the integrated error

    dydt = ( param.Kp*a - y(1) )/param.tau;

    dYdt = [dydt,dIntdt]';
    
end