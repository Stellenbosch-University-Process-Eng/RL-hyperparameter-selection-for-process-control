% backpropagation function for soft-active region of actor network
function [NN,Adjustments] = actorbackprop_soft_active_section(NN,State_1,State_2,p,temporal_diff,sampled_h,tanhPar) 

    [yrnj_output_BEFORE_SAMPLING,yrnj,z_rnj_outer] = evaluate_soft_active_region(NN,p,State_1,State_2,tanhPar); 
    yrnj_output = sampled_h; 

    % BACKWARD PASS BEGIN
    % loop though the neurons in the output layer
    for j_output_bw = 1:1:NN.k_output
        %% add backward computation
        % calculate the derivative of the activation function
        % evaluated at the output of the linear combiner of the
        % final network layer
        dfdz_outer_mu_z = tanhPar.a*tanhPar.c*( sech(tanhPar.c*z_rnj_outer(j_output_bw)) )^2;

        %% NOTE: Standard deviation squared purposefully not included in denominator
        dprobdmu = +1*( ( yrnj_output - yrnj_output_BEFORE_SAMPLING ) );

        % calculate the partial derivative of the loss with respect
        % to zLnj for the last network layer (L)
        % calculate delta_Lnj = dprobdmu*dfdz_outer_mu_z by
        delta_Lnj = dprobdmu*dfdz_outer_mu_z;

    end % end backward pass through output layer

    [NN,Adjustments] = update_soft_active_parameters(NN,...
        State_1,State_2,delta_Lnj,p,...
        temporal_diff,yrnj,1); % calculate hidden layer gradients and update all parameters of the soft active region section of the agent's policy 
    NN.output_layer_parameters(1) = 0; % do not update output layer bias parameter

end % end backpropagation function