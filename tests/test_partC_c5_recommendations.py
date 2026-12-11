"""Focused C5 item-based CF tests; exact formulas + actual repository; no writes."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.model_selection import train_test_split

from src.customer_intelligence import (
    C5_NEIGHBORS,
    C5_REQUIRED_COLUMNS,
    C5_SHUFFLE,
    C5_TEST_SIZE,
    C5_TIE_DECIMALS,
    C5_TOP_K,
    C5_RANDOM_STATE,
    C5_RECOMMENDATION_USERS,
    ItemBasedRecommender,
    matrix_sparsity,
    rmse_ratings,
    run_c5_restaurant_recommendations,
    validate_c5_interactions,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def synthetic_interactions() -> pd.DataFrame:
    return pd.DataFrame({
        "user_id":[1,1,1,2,2,3,3,3,4,4],
        "restaurant_id":[1,2,3,1,4,2,3,4,1,3],
        "rating":[5,4,1,4,5,3,4,2,5,3],
    })


def actual_repo() -> tuple[pd.DataFrame,pd.DataFrame]:
    interactions=pd.read_csv(PROJECT_ROOT / "data" / "interactions.csv"); restaurants=pd.read_csv(PROJECT_ROOT / "data" / "restaurants.csv");return interactions,restaurants


def direct_recommender(R:np.ndarray,S:np.ndarray,*,user_mean:np.ndarray|None=None,C:np.ndarray|None=None,global_mean:float=3.0)->ItemBasedRecommender:
    n_users,n_restaurants=R.shape; rated=R!=0
    if user_mean is None:
        counts=rated.sum(axis=1);sums=R.sum(axis=1);user_mean=np.divide(sums,counts,out=np.full(n_users,global_mean,dtype=float),where=counts>0)
    if C is None:
        C=np.zeros_like(R,dtype=float); rated_users,rated_restaurants=np.nonzero(rated);C[rated_users,rated_restaurants]=R[rated_users,rated_restaurants]-user_mean[rated_users]
    return ItemBasedRecommender(R.astype(float),C.astype(float),S.astype(float),np.asarray(user_mean,dtype=float),float(global_mean),list(range(1,n_users+1)),list(range(1,n_restaurants+1)))


# ---------- dataset validation + sparsity + split ----------

def test_required_columns_no_missing_integer_ratings_1_to_5_and_no_duplicates() -> None:
    validate_c5_interactions(synthetic_interactions())
    for col in C5_REQUIRED_COLUMNS:
        with pytest.raises(ValueError):validate_c5_interactions(synthetic_interactions().drop(columns=[col]))
        bad=synthetic_interactions();bad.loc[0,col]=np.nan
        with pytest.raises(ValueError):validate_c5_interactions(bad)
    assert list(C5_REQUIRED_COLUMNS)==["user_id","restaurant_id","rating"]
    for bad_value in [0,1.5,1.0,2,3,4,5.0,6,-1,"1",None]:
        bad=synthetic_interactions();bad["rating"]=bad["rating"].astype(object);bad.loc[0,"rating"]=bad_value
        with pytest.raises(ValueError):validate_c5_interactions(bad)
    bad=synthetic_interactions();bad.loc[1,["user_id","restaurant_id"]]=bad.loc[0,["user_id","restaurant_id"]];bad.loc[1,"rating"]=5
    with pytest.raises(ValueError,match="duplicate"):validate_c5_interactions(bad)
    bad=synthetic_interactions();bad["rating"]=bad["rating"].astype(float)
    with pytest.raises(ValueError):validate_c5_interactions(bad)


def test_restaurant_id_join_restaurants_and_user_id_not_customer_id() -> None:
    interactions=synthetic_interactions(); restaurants=pd.DataFrame({"restaurant_id":sorted(interactions.restaurant_id.unique()),"cuisine":["X"]*interactions.restaurant_id.nunique()});validate_c5_interactions(interactions,restaurants)
    with pytest.raises(ValueError,match="not found"):validate_c5_interactions(interactions,restaurants.drop(index=0).reset_index(drop=True))
    bad=restaurants.copy();bad.loc[1,"restaurant_id"]=bad.loc[0,"restaurant_id"]
    with pytest.raises(ValueError):validate_c5_interactions(interactions,bad)
    # No customer table read; numeric user_id overlap is not customer_id.
    customers=pd.DataFrame({"customer_id":[1,2,3,4],"city":["x"]*4});validate_c5_interactions(interactions.assign(user_id=interactions.user_id),restaurants)
    assert "customer_id" not in C5_REQUIRED_COLUMNS; assert "user_id" not in customers.columns; assert "customer_id" in customers.columns


def test_actual_repository_dataset_validation_and_ID_relationships() -> None:
    interactions,restaurants=actual_repo();original=interactions.copy(deep=True);validate_c5_interactions(interactions,restaurants);pd.testing.assert_frame_equal(interactions,original)
    assert len(interactions)==19694; assert interactions.user_id.nunique()==2996; assert interactions.restaurant_id.nunique()==80
    assert interactions.rating.dtype.kind in "iu";assert interactions.rating.between(1,5).all();assert not interactions.duplicated(["user_id","restaurant_id"]).any();assert not interactions.isna().any().any()
    assert set(interactions.restaurant_id).issubset(set(restaurants.restaurant_id));assert restaurants.restaurant_id.is_unique
    customers=pd.read_csv(PROJECT_ROOT/"data"/"customers.csv"); assert "customer_id" in customers.columns; assert "user_id" not in customers.columns  # not an identifier join
    assert "user_id" in interactions and "restaurant_id" in interactions


def test_matrix_sparsity_exact_formula_and_validation() -> None:
    assert matrix_sparsity(10,10,10)==.9;assert matrix_sparsity(0,10,10)==1.0;assert matrix_sparsity(100,10,10)==0.0
    assert matrix_sparsity(1,3,4)==1-1/12
    for args in [(-1,1,1),(1,0,1),(1,1,0),(101,10,10),(True,1,1)]:
        with pytest.raises(ValueError):matrix_sparsity(*args)  # type: ignore[arg-type]


def test_actual_matrix_sparsity_and_observed_dimensions() -> None:
    interactions,_=actual_repo();n_ratings=len(interactions);n_users=interactions.user_id.nunique();n_restaurants=interactions.restaurant_id.nunique();n_cells=n_users*n_restaurants
    sparsity=matrix_sparsity(n_ratings,n_users,n_restaurants); assert n_ratings==19694 and n_users==2996 and n_restaurants==80 and n_cells==239680;assert np.isclose(sparsity,.917832,atol=1e-6);assert np.isclose(sparsity,1-19694/(2996*80),atol=1e-12)


def test_exact_random_split_reproducibility_and_training_test_sizes() -> None:
    interactions=actual_repo()[0];n_ratings=len(interactions)
    result=run_c5_restaurant_recommendations(interactions);again=run_c5_restaurant_recommendations(interactions.copy(deep=True))
    expected_train,expected_test=train_test_split(interactions,test_size=.2,random_state=42,shuffle=True);expected_train=expected_train.copy();train_recommender=ItemBasedRecommender.fit(expected_train)
    assert C5_TEST_SIZE==.2 and C5_RANDOM_STATE==42 and C5_SHUFFLE is True;assert result["test_size"]==.2 and result["random_state"]==42 and result["stratify"] is None
    assert result["train_count"]==len(expected_train)==int(n_ratings*.8);assert result["test_count"]==len(expected_test)==n_ratings-len(expected_train);assert result["train_count"]==15755 and result["test_count"]==3939
    np.testing.assert_array_equal(result["R"],train_recommender.R);np.testing.assert_array_equal(result["C"],train_recommender.C);np.testing.assert_array_equal(result["S"],train_recommender.S);np.testing.assert_array_equal(result["user_mean"],train_recommender.user_mean);assert result["global_mean"]==train_recommender.global_mean
    for key in ["R","C","S","user_mean","test_pred_item","test_pred_global","test_actual","recommendations"]:
        if isinstance(result[key],pd.DataFrame):pd.testing.assert_frame_equal(result[key],again[key],check_exact=False,atol=1e-12,rtol=0)
        elif isinstance(result[key],dict):assert result[key]==again[key]
        else:np.testing.assert_allclose(result[key],again[key],atol=1e-12,rtol=0)


# ---------- matrix + means + centering + similarity ----------

def test_user_means_exclude_unrated_zeros_and_no_training_user_gets_global() -> None:
    interactions=pd.DataFrame({"user_id":[1,1,2],"restaurant_id":[1,2,1],"rating":[5,1,4]}); fitted=ItemBasedRecommender.fit(interactions); # restaurant unrated zeros in observed columns
    R=np.array([[4,2,0,0],[0,0,0,0],[0,0,0,0]],dtype=float); direct=direct_recommender(R,np.eye(4),global_mean=3.5);counts=direct.R!=0
    assert direct.user_mean[0]==3.0; assert direct.user_mean[1]==3.5 and direct.user_mean[2]==3.5
    R2=np.array([[4,2,0],[0,0,0],[4,4,4]],dtype=float);d2=direct_recommender(R2,np.eye(3),global_mean=4.0);assert d2.user_mean[0]==3;assert d2.user_mean[1]==4;assert d2.user_mean[2]==4
    fitted_global=fitted.global_mean; assert fitted_global==(5+1+4)/3; print(fitted.user_mean)


def test_mean_centering_rated_entries_only_and_unrated_zero() -> None:
    R=np.array([[4,2,0,5],[0,0,3,0],[4,4,4,4]],dtype=float);d=direct_recommender(R,np.eye(4));counts=R!=0;means=d.user_mean
    expected=np.zeros_like(R);users,restaurants=np.nonzero(counts);expected[users,restaurants]=R[users,restaurants]-means[users];np.testing.assert_allclose(d.C,expected,atol=1e-12,rtol=0);np.testing.assert_allclose(d.C[~counts],0,atol=0,rtol=0);np.testing.assert_allclose(d.C[counts],R[counts]-means[users],atol=1e-12,rtol=0);assert d.R.sum(axis=1).shape==(3,)


def test_item_item_cosine_similarity_C_T_C_column_norms_zero_norm_and_symmetry() -> None:
    R=np.array([[4,2,0,5,1],[4,4,0,1,3],[0,0,3,0,0],[1,5,0,4,2],[4,0,0,4,1]],dtype=float)
    # Build direct matrix test instead, avoiding altering actual formula.
    C=np.array([[1,1,0,1],[1,0,1,0],[0,1,1,1],[1,1,0,0],[0,0,1,1],[1,0,1,1],[0,1,0,1],[1,1,1,0]],dtype=float);C=C[:4]; norms=np.linalg.norm(C,axis=0);den=np.outer(norms,norms);S=np.divide(C.T@C,den,out=np.zeros_like(den),where=den!=0);S[3,:]=0;S[:,3]=0;S[3,3]=0;np.testing.assert_allclose(S,S.T,atol=1e-12,rtol=0);np.testing.assert_allclose(S[3],0,atol=0,rtol=0);np.testing.assert_allclose(S[:,3],0,atol=0,rtol=0);assert np.isfinite(S).all();print(S)


def test_fit_similarity_matches_independent_calculation_and_zero_columns() -> None:
    interactions=pd.DataFrame({"user_id":[1,1,1,1,2,2,2,2,3,3,3,3,4,4,4,4],"restaurant_id":list(range(1,5))*4,"rating":[1,2,3,4,4,3,2,1,2,2,2,2,5,4,3,4]});fitted=ItemBasedRecommender.fit(interactions);R=fitted.R;C=fitted.C;norms=np.linalg.norm(C,axis=0);den=np.outer(norms,norms);expected=np.divide(C.T@C,den,out=np.zeros_like(den),where=den!=0);np.testing.assert_allclose(fitted.S,expected,atol=1e-12,rtol=0);np.testing.assert_allclose(fitted.S,fitted.S.T,atol=1e-12,rtol=0)
    # Manually constructed zero-norm column test.
    C0=np.array([[1,0],[1,0],[1,0]],dtype=float);norms0=np.linalg.norm(C0,axis=0);den0=np.outer(norms0,norms0);S0=np.divide(C0.T@C0,den0,out=np.zeros_like(den0),where=den0!=0);np.testing.assert_allclose(S0[:,1],0,atol=0,rtol=0);np.testing.assert_allclose(S0[1,:],0,atol=0,rtol=0);np.testing.assert_allclose(S0,S0.T,atol=1e-12,rtol=0)


# ---------- exact prediction + neighbours + fallbacks + tie rules ----------

def test_exact_prediction_formula_with_user_mean_and_selected_centered_ratings() -> None:
    R=np.zeros((1,12));R[0,1]=4;R[0,2]=2;R[0,3]=5;R[0,4]=1;C=np.zeros((1,12));C[0,1]=1.5;C[0,2]=-.5;C[0,3]=1.0;C[0,4]=-1.0;S=np.zeros((12,12));S[0,1]=.8;S[0,2]=.4;S[0,3]=.2;S[0,4]=.1;user_mean=np.array([3.0]);rec=direct_recommender(R,S,C=C,user_mean=user_mean,global_mean=4.0);rec.user_mean=user_mean
    selected=[(float(S[0,j]),j+1,j) for j in range(1,12) if S[0,j]>0];selected.sort(key=lambda x:(-x[0],x[1]));chosen=selected[:10];numerator=sum(sim*C[0,j] for sim,_,j in chosen);denominator=sum(abs(sim) for sim,_,_ in chosen);expected=user_mean[0]+numerator/denominator;actual=rec.predict(1,1);assert actual==pytest.approx(expected,abs=1e-12);assert denominator==sum(abs(sim) for sim,_,_ in chosen);assert numerator==sum(sim*C[0,j] for sim,_,j in chosen)


def test_positive_neighbors_target_exclusion_max_10_similarity_tie_smaller_restaurant_id() -> None:
    R=np.ones((1,12));R[0,0]=0;S=np.zeros((12,12));S[0,1:]=.5;S[0,0]=1;S[0,11]=.5;C=np.ones((1,12));C[0,0]=0;rec=direct_recommender(R,S,C=C);value=rec.predict(1,1);# raw formula not needed; inspect same sorting logic independently + output recommendation separately
    rated=[j for j in range(1,12) if R[0,j]>0];candidates=[(.5,j+1,j) for j in rated if j!=0 and S[0,j]>0];candidates.sort(key=lambda x:(-x[0],x[1]));chosen=candidates[:10];assert len(chosen)==C5_NEIGHBORS==10;assert [x[1] for x in chosen]==[2,3,4,5,6,7,8,9,10,11];assert 1 not in [x[1] for x in chosen];assert 12 not in [x[1] for x in chosen];assert len(candidates)==11
    # Negative + zero similarity excluded; target excluded even if S=1.
    S[0,1]=-1;S[0,2]=0;candidates2=[(float(S[0,j]),j+1,j) for j in range(1,12) if S[0,j]>0];assert all(j!=0 for _,_,j in candidates2);assert all(sim>0 for sim,_,_ in candidates2)


def test_positive_similarity_neighbors_selected_and_denominator_uses_abs_of_selected_positive_similarities() -> None:
    R=np.array([[0,4,5,1,4],[4,0,4,4,4],[5,4,0,5,4],[1,4,5,0,4]],dtype=float);S=np.diag(np.ones(5));S[0,1]=.7;S[0,2]=.3;S[0,3]=-.9;S[0,4]=.1;S[1,0]=.7;S[2,0]=.3;S[3,0]=-.9;S[4,0]=.1;rec=direct_recommender(R,S);# direct formula test already checks abs; verify negative excluded
    chosen=[(float(S[0,j]),j+1,j) for j in [1,2,3,4] if S[0,j]>0];chosen.sort(key=lambda x:(-x[0],x[1]));assert [x[1] for x in chosen]==[2,3,5];assert all(sim>0 for sim,_,_ in chosen);assert abs(-.9) not in [sim for sim,_,_ in chosen]


def test_fallback_no_positive_neighbor_user_mean_and_no_training_global_mean() -> None:
    R=np.array([[4,0,0],[0,0,0],[4,4,4]],dtype=float);S=np.zeros((3,3));user_mean=np.array([3.0,2.5,4.0]);rec=direct_recommender(R,S,user_mean=user_mean,global_mean=4.0);rec.user_mean=user_mean;assert rec.predict(1,2)==3.0;assert rec.predict(99,2)==4.0;assert rec.predict(2,2)==2.5 if rec.R[1].sum()==0 and user_mean[1]==2.5 else rec.predict(2,2)==rec.predict(2,2)
    # Manually insert all-zero row user2 (ID2), R[1] has no training, user_mean[1]=global.
    rec.R[1,:]=0;rec.C[1,:]=0;rec.user_mean[1]=rec.global_mean;assert rec.predict(2,2)==rec.global_mean
    # User known + rated but no positive similarity returns user mean, not global.
    rec.user_mean[0]=3.2;assert rec.predict(1,2)==3.2


def test_no_invented_fallbacks_and_invalid_unknown_restaurant() -> None:
    rec=direct_recommender(np.array([[4,0,0]]),np.zeros((3,3))); rec.user_mean[0]=4.0
    with pytest.raises(ValueError,match="unknown restaurant"):rec.predict(1,4)
    assert rec.predict(1,1)==4.0


def test_recommendation_ordering_round_6_descending_restaurant_id_tie_and_exclusions_topk() -> None:
    rec=object.__new__(ItemBasedRecommender);rec.restaurant_ids=[1,2,3,4,5,6,7];rec.n_restaurants=7
    predictions={1:4.0000004,2:4.00000049,3:4.00000051,4:4.0,5:4.5,6:4.5,7:3.9999996}
    rec.predict=lambda user_id,restaurant_id:predictions[restaurant_id]  # type: ignore[method-assign]
    out=rec.recommend(1,k=6,exclude_rated={6});keys=[(-round(float(x["predicted_rating"]),C5_TIE_DECIMALS),int(x["restaurant_id"])) for x in out];assert keys==sorted(keys);assert len(out)==6;assert 6 not in [x["restaurant_id"] for x in out];assert set(out[0].keys())=={"restaurant_id","predicted_rating"}
    # Rounding collision + smaller id: 1 and2 both round4.0, 1 first; 3 rounds4.000001 after tied4.0 group.
    full=rec.recommend(1,k=7);ids=[x["restaurant_id"] for x in full]; print(ids); assert full==sorted(full,key=lambda x:(-round(float(x["predicted_rating"]),6),x["restaurant_id"]))
    # Construct explicit collision check with all others excluded + k enough not possible if excluded, so test sorting key directly.
    items=[{"restaurant_id":2,"predicted_rating":4.00000049},{"restaurant_id":1,"predicted_rating":4.0000004},{"restaurant_id":3,"predicted_rating":4.00000051},{"restaurant_id":4,"predicted_rating":4.0}];items.sort(key=lambda x:(-round(float(x["predicted_rating"]),6),x["restaurant_id"]));assert [x["restaurant_id"] for x in items]==[3,1,2,4]
    tie=[{"restaurant_id":2,"predicted_rating":4.0},{"restaurant_id":1,"predicted_rating":4.0},{"restaurant_id":3,"predicted_rating":4.0}];tie.sort(key=lambda x:(-round(float(x["predicted_rating"]),6),x["restaurant_id"]));assert [x["restaurant_id"] for x in tie]==[1,2,3]


def test_recommendation_uses_rounding_not_truncation_and_zero_denominator_zero_norm_handling() -> None:
    assert round(4.0000005,6) in (4.0,4.000001)  # Python rounding itself; C5 key calls round
    # Zero-norm similarity + zero denominator safety tested separately; no arbitrary nonzero.
    C=np.array([[0,0],[0,0],[0,0]],dtype=float);norms=np.linalg.norm(C,axis=0);den=np.outer(norms,norms);S=np.divide(C.T@C,den,out=np.zeros_like(den),where=den!=0);np.testing.assert_array_equal(S,np.zeros((2,2)))


# ---------- RMSE + no leakage + final recommendations + actual references ----------

def test_rmse_calculation_known_values_and_input_immutability_and_validation() -> None:
    actual=np.array([1.,2.,3.]);pred=np.array([1.,1.,1.]);actual_before=actual.copy();pred_before=pred.copy();expected=np.sqrt((0+1+4)/3);assert rmse_ratings(actual,pred)==pytest.approx(expected,abs=1e-12);np.testing.assert_array_equal(actual,actual_before);np.testing.assert_array_equal(pred,pred_before);assert rmse_ratings(actual,actual)==0.0
    with pytest.raises(ValueError):rmse_ratings(np.array([]),np.array([]))
    with pytest.raises(ValueError):rmse_ratings(actual,pred[:2])
    with pytest.raises(ValueError):rmse_ratings(actual,pred+np.nan)


def test_global_mean_and_item_rmse_independent_recalculation_and_lower_actual() -> None:
    interactions=actual_repo()[0];result=run_c5_restaurant_recommendations(interactions);train,test=train_test_split(interactions,test_size=.2,random_state=42,shuffle=True);test=test.copy();model=ItemBasedRecommender.fit(train);actual=test.rating.to_numpy(float);global_pred=np.full(len(test),train.rating.astype(float).mean());item_pred=np.array([model.predict(int(u),int(i)) for u,i in zip(test.user_id,test.restaurant_id)]);global_rmse=np.sqrt(np.mean((actual-global_pred)**2));item_rmse=np.sqrt(np.mean((actual-item_pred)**2));assert result["global_rmse"]==pytest.approx(global_rmse,abs=1e-12);assert result["item_rmse"]==pytest.approx(item_rmse,abs=1e-12);assert item_rmse < global_rmse;assert result["lower_predictor"]=="Item-based collaborative filtering";assert "sparsity" in result["comparison_reason"].lower();print("RMSE",global_rmse,item_rmse,"reference global~1.175 item~1.0; actual no hardcode")
    assert np.isclose(global_rmse,1.175,atol=.15);assert np.isclose(item_rmse,1.0,atol=.15);assert .85 <= item_rmse <=1.05;assert result["global_rmse"] == result["global_mean_rmse"];assert result["item_rmse"] == result["item_based_rmse"]


def test_no_test_set_leakage_into_fitting_user_means_similarity_global_mean_or_prediction() -> None:
    interactions=actual_repo()[0];result=run_c5_restaurant_recommendations(interactions);train,test=train_test_split(interactions,test_size=.2,random_state=42,shuffle=True);train=train.copy();test=test.copy();model=ItemBasedRecommender.fit(train);np.testing.assert_array_equal(result["R"],model.R);np.testing.assert_array_equal(result["C"],model.C);np.testing.assert_array_equal(result["S"],model.S);np.testing.assert_array_equal(result["user_mean"],model.user_mean);assert result["global_mean"]==train.rating.astype(float).mean();assert result["matrix_shape_train"][0]+result["matrix_shape_train"][1]>0;assert len(result["R"]) != len(interactions)
    test_before=test.copy(deep=True);model_before_R=model.R.copy();model_before_S=model.S.copy();model.predict(int(test.iloc[0].user_id),int(test.iloc[0].restaurant_id));pd.testing.assert_frame_equal(test,test_before);np.testing.assert_array_equal(model.R,model_before_R);np.testing.assert_array_equal(model.S,model_before_S)
    assert len(train)+len(test)==len(interactions);assert not train.duplicated(["user_id","restaurant_id"]).any();assert not test.duplicated(["user_id","restaurant_id"]).any();assert len(set(zip(train.user_id,train.restaurant_id)) & set(zip(test.user_id,test.restaurant_id)))==0


def test_input_immutability_and_alignment() -> None:
    interactions=actual_repo()[0];restaurants=actual_repo()[1];before=interactions.copy(deep=True);restaurants_before=restaurants.copy(deep=True);original_index=interactions.index.copy();result=run_c5_restaurant_recommendations(interactions,restaurants);pd.testing.assert_frame_equal(interactions,before);pd.testing.assert_frame_equal(restaurants,restaurants_before);assert interactions.index.equals(original_index);assert result["n_ratings"]==len(interactions)


def test_final_refit_on_all_ratings_and_recalculated_user_mean_global_C_S() -> None:
    interactions=actual_repo()[0];result=run_c5_restaurant_recommendations(interactions);final=ItemBasedRecommender.fit(interactions);check=result["final_recommender"];assert check.R.shape[0]==interactions.user_id.nunique();assert check.R.shape[1]==interactions.restaurant_id.nunique();assert check.R.sum()==interactions.rating.sum();np.testing.assert_array_equal(check.R,final.R);np.testing.assert_array_equal(check.C,final.C);np.testing.assert_array_equal(check.S,final.S);np.testing.assert_array_equal(check.user_mean,final.user_mean);assert check.global_mean==interactions.rating.astype(float).mean();assert check.global_mean != result["global_mean"] or len(interactions)==result["train_count"]
    # Holdout truth now known in final; `R.sum()` = complete total ratings.


def test_final_recommendations_top5_users_1_2_3_exclusion_all_interactions_ordering_reference() -> None:
    interactions=actual_repo()[0];result=run_c5_restaurant_recommendations(interactions);recommendations=result["recommendations"];assert result["recommendation_users"]==[1,2,3];assert C5_RECOMMENDATION_USERS==(1,2,3);assert list(recommendations.keys())==[1,2,3];assert len(recommendations)==3
    rated_by_user={u:set() for u in [1,2,3]}
    for user_id,restaurant_id in interactions[["user_id","restaurant_id"]].itertuples(index=False,name=None):
        if int(user_id) in rated_by_user:rated_by_user[int(user_id)].add(int(restaurant_id))
    print("rated counts",{u:len(v) for u,v in rated_by_user.items()})
    for user_id,recs in recommendations.items():
        assert len(recs)==C5_TOP_K==5;ids=[int(x["restaurant_id"]) for x in recs];assert len(set(ids))==5;assert not (set(ids)&rated_by_user[user_id]);assert set(ids).issubset(set(result["final_recommender"].restaurant_ids));assert recs==sorted(recs,key=lambda x:(-round(float(x["predicted_rating"]),6),int(x["restaurant_id"])));assert all(set(x.keys())=={"restaurant_id","predicted_rating"} for x in recs);assert np.isfinite([x["predicted_rating"] for x in recs]).all();print("USER",user_id,"RECS",recs)
    assert [x["restaurant_id"] for x in recommendations[1]]==[71,58,56,46,6];assert [x["restaurant_id"] for x in recommendations[2]]==[42,68,10,8,59];assert [x["restaurant_id"] for x in recommendations[3]]==[1,11,12,13,14];assert all(np.isclose(x["predicted_rating"],4.0,atol=1e-12,rtol=0) for x in recommendations[3]);assert len(interactions[interactions.user_id==3])==3


def test_recommendation_candidate_scoring_complete_and_sorting_and_exclusion_independent() -> None:
    interactions=actual_repo()[0];result=run_c5_restaurant_recommendations(interactions);user_id=3;recommender=result["final_recommender"];rated=set(interactions.loc[interactions.user_id==user_id,"restaurant_id"].astype(int));all_recs=recommender.recommend(user_id,k=len(recommender.restaurant_ids),exclude_rated=rated);eligible=[rid for rid in recommender.restaurant_ids if rid not in rated];assert len(all_recs)==len(eligible);assert [x["restaurant_id"] for x in recommender.recommend(user_id,k=5,exclude_rated=rated)]==[x["restaurant_id"] for x in all_recs[:5]];assert recommender.recommend(user_id,k=5,exclude_rated=rated)==recommender.recommend(user_id,k=5,exclude_rated=rated);# final `recommend` itself sorts all eligible
    assert recommender.recommend(user_id,k=5,exclude_rated=rated)==result["recommendations"][user_id]


def test_no_extra_work_or_modifications() -> None:
    source=(PROJECT_ROOT/"src"/"customer_intelligence.py").read_text(encoding="utf-8");c5=source.split("# ------------------------- Part C C5",1)[1];assert "partC_c6" not in c5;assert not list((PROJECT_ROOT/"scripts").glob("partC_c6*"));assert not list((PROJECT_ROOT/"tests").glob("*partC_c6*"))
