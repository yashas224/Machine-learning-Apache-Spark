package org.example.ml.linear_regression;

import org.apache.log4j.Level;
import org.apache.log4j.Logger;
import org.apache.spark.ml.evaluation.RegressionEvaluator;
import org.apache.spark.ml.feature.OneHotEncoderEstimator;
import org.apache.spark.ml.feature.StringIndexer;
import org.apache.spark.ml.feature.VectorAssembler;
import org.apache.spark.ml.param.ParamMap;
import org.apache.spark.ml.regression.LinearRegression;
import org.apache.spark.ml.regression.LinearRegressionModel;
import org.apache.spark.ml.tuning.ParamGridBuilder;
import org.apache.spark.ml.tuning.TrainValidationSplit;
import org.apache.spark.ml.tuning.TrainValidationSplitModel;
import org.apache.spark.sql.Dataset;
import org.apache.spark.sql.Row;
import org.apache.spark.sql.SparkSession;

import static org.apache.spark.sql.functions.col;
import static org.apache.spark.sql.functions.when;

/*
Model building for /student-data to predict how many videos/chapters will a student watch next month
 */
public class StudentModel {
  public static void main(String[] args) {
    Logger.getLogger("org.apache").setLevel(Level.WARN);
    SparkSession spark = SparkSession
       .builder()
       .appName("StudentModel")
       .master("local[*]")
       .getOrCreate();

    Dataset<Row> ds = spark.read().option("header", true).option("inferSchema", "true")
       .csv("src/main/resources/student-data/*.csv");

    ds = ds.filter(col("is_cancelled").equalTo("false")).drop("observation_date", "is_cancelled");

    ds = ds.withColumn("firstSub", when(col("firstSub").isNull(), 0).otherwise(col("firstSub")));
    ds = ds.withColumn("last_month_views", when(col("last_month_views").isNull(), 0).otherwise(col("last_month_views")));
    ds = ds.withColumn("next_month_views", when(col("next_month_views").isNull(), 0).otherwise(col("next_month_views")));
    ds = ds.withColumn("all_time_views", when(col("all_time_views").isNull(), 0).otherwise(col("all_time_views")));
    ds = ds.withColumnRenamed("next_month_views", "label");
//------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------

    ds = new StringIndexer().setInputCol("payment_method_type")
       .setOutputCol("payment_method_type_index")
       .fit(ds).transform(ds);

    ds = new StringIndexer().setInputCol("country")
       .setOutputCol("country_index")
       .fit(ds).transform(ds);

    ds = new StringIndexer().setInputCol("rebill_period_in_months")
       .setOutputCol("rebill_period_in_months_index")
       .fit(ds).transform(ds);

    OneHotEncoderEstimator oneHotEncoder = new OneHotEncoderEstimator();
    ds = oneHotEncoder.setInputCols(new String[]{"payment_method_type_index", "country_index", "rebill_period_in_months_index"})
       .setOutputCols(new String[]{"payment_method_type_vector", "country_vector", "rebill_period_in_months_vector"})
       .fit(ds).transform(ds);
//------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------

    VectorAssembler assembler = new VectorAssembler()
       .setInputCols(new String[]{"payment_method_type_vector", "country_vector", "rebill_period_in_months_vector", "firstSub", "age", "all_time_views", "last_month_views"})
       .setOutputCol("features");
    ds = assembler.transform(ds).select("features", "label");

    ds.show();
//------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------

    Dataset<Row>[] randomSplit = ds.randomSplit(new double[]{0.9, 0.1});
    Dataset<Row> trainSet = randomSplit[0];
    Dataset<Row> withHoldSet = randomSplit[1];

    //------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
    LinearRegression linearRegression = new LinearRegression();
    ParamMap[] paramMaps = new ParamGridBuilder().addGrid(linearRegression.regParam(), new double[]{0.01, 0.1, 0.3, 0.5, 0.7, 1})
       .addGrid(linearRegression.elasticNetParam(), new double[]{0, 0.5, 1})
       .build();

    TrainValidationSplit trainValidationSplit = new TrainValidationSplit()
       .setEstimator(linearRegression)
       .setEvaluator(new RegressionEvaluator().setMetricName("r2"))
       .setEstimatorParamMaps(paramMaps)
       .setTrainRatio(0.9);

    TrainValidationSplitModel model = trainValidationSplit.fit(trainSet);
    LinearRegressionModel linearRegressionModel = (LinearRegressionModel) model.bestModel();

    System.out.println("r2 for trainedSet :" + linearRegressionModel.summary().r2());
    System.out.println("r2 for withHoldSet :" + linearRegressionModel.evaluate(withHoldSet).r2());
  }
}
